"""Settlement-004 Humanoid CAP-INC Simulation Impact & OCE Fab Handoff emitter.

AI-assisted personal hobby and learning prototype. Consumes the frozen Phase 3
``settlement-004`` allocation outputs vendored byte-exact from
``habitat-resource-sandbox`` (commit ``6bc04917``):

- ``examples/settlement-004/allocation/counterfactual-cap-inc.csv``
- ``examples/settlement-004/allocation/humanoid-gaps.csv``
- ``examples/settlement-004/allocation/site-summary.csv``

and cross-references:

- ``examples/settlement-004/scenario.json``
- ``examples/settlement-003/capability-roadmap.json`` (``373`` h one-time OCE
  fab-bay build across 7 roadmap sites)
- ``examples/settlement-004/fleet-relief-analysis.json`` (``+1`` Pocket Pal
  relief trade study on pinched sites plus unlocked ``deep-space-ship`` unit)
- ``examples/settlement-004/operations-contribution.json``
- ``robots/pocket-pal/profile.json``

Emits canonical ``examples/settlement-004/cap-inc-simulation-impact.json``
(``schema: "humanoid-cap-inc-simulation-impact/1"``) quantifying exact per-site
and portfolio counterfactual lift across ``baseline_r0``,
``post_cap_inc_same_fleet``, and ``post_cap_inc_with_fleet_relief``, exposing
the 6-habitat same-fleet saturation bottleneck and ``orbital-station``'s
``10.3125`` h/wk residual ``<= S2`` overflow above the ``164.5`` h/wk ``S3``
floor, and computing the simulated ``~1.11`` weeks equivalent OCE fab-bay
payback ratio strictly as synthetic ``R0`` bookkeeping.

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

from .capability_roadmap import (
    CAPABILITY_INCREMENT_SPECS,
    DEFAULT_CAPABILITY_ROADMAP_RELPATH,
    GAPS_CSV_COLUMNS,
    OCE_BAY_FAB_01_WEEKLY_HOURS,
    OCE_WO_ROB_001_WEEKLY_HOURS,
    OCE_WO_ROB_002_WEEKLY_HOURS,
    SITE_SUMMARY_CSV_COLUMNS,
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
    DEFAULT_OPERATIONS_CONTRIBUTION_V4_RELPATH,
    DEFAULT_SCENARIO_V4_RELPATH,
    validate_fleet_relief_analysis,
)
from .settlement_004_contract import (
    OperationsError,
    SCENARIO_ID as EXPECTED_SCENARIO_V4_ID,
    SCENARIO_SCHEMA as SCENARIO_V4_SCHEMA,
    canonical_json,
    fmt_decimal,
    load_scenario,
    parse_nonneg_decimal_str,
    sha256_bytes,
    validate_contribution,
)
from .task import TaskContractError, _list, _object, _text

CAP_INC_IMPACT_SCHEMA = "humanoid-cap-inc-simulation-impact/1"
HUB_REPO = "habitat-resource-sandbox"
HUB_ALLOCATION_V4_COMMIT = "6bc04917"

DEFAULT_COUNTERFACTUAL_CSV_RELPATH = (
    "examples/settlement-004/allocation/counterfactual-cap-inc.csv"
)
DEFAULT_HUMANOID_GAPS_V4_CSV_RELPATH = (
    "examples/settlement-004/allocation/humanoid-gaps.csv"
)
DEFAULT_SITE_SUMMARY_V4_CSV_RELPATH = (
    "examples/settlement-004/allocation/site-summary.csv"
)
DEFAULT_CAP_INC_IMPACT_RELPATH = (
    "examples/settlement-004/cap-inc-simulation-impact.json"
)

DEFAULT_GENERATED_BY_IMPACT = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-cap-inc-impact "
    "--out examples/settlement-004/cap-inc-simulation-impact.json"
)

# Exact byte-length and SHA-256 pins for the frozen Phase 3 CSVs vendored from
# habitat-resource-sandbox commit 6bc04917.
PINNED_COUNTERFACTUAL_CSV_BYTES = 6279
PINNED_COUNTERFACTUAL_CSV_SHA256 = (
    "dda2488f7ee05d3e9878482934e469fc5c8245400f486cda65e166008ebf0776"
)
PINNED_HUMANOID_GAPS_V4_CSV_BYTES = 3226
PINNED_HUMANOID_GAPS_V4_CSV_SHA256 = (
    "defe90eb3ca043705a3e7e70615d07c49797d7683213d4c200d59b37da5a3624"
)
PINNED_SITE_SUMMARY_V4_CSV_BYTES = 1432
PINNED_SITE_SUMMARY_V4_CSV_SHA256 = (
    "14bfa63719dc28f845a0505269a60aeffb91675e274f39c168cc789db6f5aac2"
)

COUNTERFACTUAL_CSV_COLUMNS: tuple[str, ...] = (
    "scenario_name",
    "site_id",
    "tier",
    "total_demand_hours",
    "automated_hours",
    "crew_hours",
    "unallocated_hours",
    "automation_fraction",
    "humanoid_capacity_hours",
    "humanoid_allocated_hours",
    "humanoid_remaining_hours",
    "humanoid_saturated",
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

COUNTERFACTUAL_SCENARIO_ORDER: tuple[str, ...] = (
    "baseline_r0",
    "post_cap_inc_same_fleet",
    "post_cap_inc_with_fleet_relief",
)

SCENARIO_DESCRIPTIONS: dict[str, str] = {
    "baseline_r0": (
        "Unmodified 20-repo settlement-004 R0 baseline allocation across all 9 sites "
        "(including unlocked comparative_transit_ledger deep-space-ship at 21 h/wk)."
    ),
    "post_cap_inc_same_fleet": (
        "Counterfactual R0 simulation unlocking CAP-INC-01..06 (5 hardware gap skills "
        "on active humanoid sites excluding satellite-platform plus CAP-INC-04 S2-to-S0 "
        "software triage split on mask-QC audits) while holding baseline humanoid weekly "
        "capacity unchanged at 300.38001 h/wk to expose fleet saturation."
    ),
    "post_cap_inc_with_fleet_relief": (
        "Counterfactual R0 simulation combining CAP-INC-01..06 unlocks with +1 Pocket Pal "
        "unit fleet relief (+42 h/wk on gravity/terrestrial sites, +21 h/wk on microgravity "
        "sites orbital-station and deep-space-ship, 0 h/wk on satellite-platform; total "
        "humanoid pool 594.38001 h/wk)."
    ),
}

EXPECTED_SAME_FLEET_SATURATED_SITES: tuple[str, ...] = (
    "earth-subsurface",
    "moon-subsurface",
    "mars-subsurface",
    "earth-underwater",
    "orbital-station",
    "sky-island",
)
EXPECTED_WITH_FLEET_RELIEF_SATURATED_SITES: tuple[str, ...] = ("orbital-station",)

ZERO = Decimal("0")
HUNDRED = Decimal("100")

# Exact Phase 3 settlement-004 unique <= S2 ceiling and S3 floor (habitat-resource-sandbox 6bc04917).
PORTFOLIO_UNIQUE_S2_CEILING_HOURS_PER_WEEK = Decimal("345.1875")
PORTFOLIO_S3_FLOOR_HOURS_PER_WEEK = Decimal("164.5")
ORBITAL_STATION_LONGEVITY_S3_FLOOR_HOURS_PER_WEEK = Decimal("17")
DEEP_SPACE_OCE_FAB_CAPACITY_HOURS_PER_WEEK = Decimal("14")

# Multi-skill tasks missing more than one humanoid skill in settlement-004/allocation/humanoid-gaps.csv.
# Each appears in two skill rows, reconciling 392.1875 - 47 = 345.1875 h/wk unique <= S2 ceiling.
SETTLEMENT_004_OVERLAPPING_MULTI_SKILL_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "organoid-oxygen-lab:perfusion-oxygen-boundary-setup",
        "missing_skills": ("instrument_operation", "liquid_handling"),
        "increment_ids": ("CAP-INC-01", "CAP-INC-02"),
        "site_count": 6,
        "overlap_hours_per_week": Decimal("24"),
        "note": (
            "Requires BOTH CAP-INC-01 (instrument_operation) and CAP-INC-02 (liquid_handling) "
            "across the 6 enclosed habitats (4 h/wk x 6 = 24 h/wk)."
        ),
    },
    {
        "task_id": "organoid-phenotyping:culture-media-exchange",
        "missing_skills": ("liquid_handling", "sterile_technique"),
        "increment_ids": ("CAP-INC-02", "CAP-INC-06"),
        "site_count": 6,
        "overlap_hours_per_week": Decimal("21"),
        "note": (
            "Requires BOTH CAP-INC-02 (liquid_handling) and CAP-INC-06 (sterile_technique) "
            "across the 6 enclosed habitats (3.5 h/wk x 6 = 21 h/wk); sterile_fluid_path=false."
        ),
    },
    {
        "task_id": "rural-florida-agriculture:deep-space-capillary-hydroponics-irrigation-maintenance",
        "missing_skills": ("liquid_handling", "irrigation_maintenance"),
        "increment_ids": ("CAP-INC-02", "CAP-INC-05"),
        "site_count": 1,
        "overlap_hours_per_week": Decimal("2"),
        "note": (
            "New settlement-004 deep-space-ship task (2 h/wk) requiring BOTH CAP-INC-02 "
            "(liquid_handling) and CAP-INC-05 (irrigation_maintenance)."
        ),
    },
)

REQUIRED_TRUE_GOVERNANCE_FLAGS: tuple[str, ...] = (
    "simulation_only",
    "counterfactual_simulation_only",
    "human_review_required",
    "gates_unresolved",
)
REQUIRED_FALSE_GOVERNANCE_FLAGS: tuple[str, ...] = (
    "physical_operation_authorized",
    "sterile_fluid_path",
    "manufacturing_release",
    "fabrication_release",
    "eligible_for_fabrication",
)


def _r0_scenario_governance() -> dict[str, Any]:
    """Return canonical R0 simulation-only governance flags for a counterfactual scenario."""
    return {
        "bg_gates_status": "UNRESOLVED",
        "counterfactual_simulation_only": True,
        "eligible_for_fabrication": False,
        "fabrication_release": False,
        "gates_unresolved": True,
        "human_review_required": True,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
        "readiness": HUMANOID_READINESS,
        "simulation_only": True,
        "sterile_fluid_path": False,
    }


def _parse_counterfactual_csv(
    path: Path,
    declared_sites: list[str],
) -> tuple[dict[str, dict[str, dict[str, Any]]], bytes]:
    """Read and strictly validate examples/settlement-004/allocation/counterfactual-cap-inc.csv."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read counterfactual CSV {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskContractError(f"counterfactual CSV {path} is not valid UTF-8: {exc}") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != COUNTERFACTUAL_CSV_COLUMNS:
        raise TaskContractError(
            f"counterfactual CSV header mismatch at {path}: expected "
            f"{list(COUNTERFACTUAL_CSV_COLUMNS)!r}, got {reader.fieldnames!r}"
        )

    expected_site_set = set(declared_sites) | {"PORTFOLIO_TOTAL"}
    by_scenario: dict[str, dict[str, dict[str, Any]]] = {}

    for row_num, row in enumerate(reader, start=2):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(
                f"counterfactual CSV row {row_num} has malformed column count"
            )
        scenario_name = _text(row["scenario_name"], f"counterfactual row {row_num}.scenario_name")
        if scenario_name not in COUNTERFACTUAL_SCENARIO_ORDER:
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
            auto_frac = parse_nonneg_decimal_str(row["automation_fraction"])
            hum_cap = parse_nonneg_decimal_str(row["humanoid_capacity_hours"])
            hum_alloc = parse_nonneg_decimal_str(row["humanoid_allocated_hours"])
            hum_rem = parse_nonneg_decimal_str(row["humanoid_remaining_hours"])
            crew_freed = parse_nonneg_decimal_str(row["crew_hours_freed_vs_baseline"])
            long_demand = parse_nonneg_decimal_str(row["unique_longevity_demand_hours"])
            long_auto = parse_nonneg_decimal_str(row["unique_longevity_automated_hours"])
            long_crew = parse_nonneg_decimal_str(row["unique_longevity_crew_hours"])
            long_frac = parse_nonneg_decimal_str(row["unique_longevity_automation_fraction"])
        except ValueError as exc:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}) invalid decimal: {exc}"
            ) from exc

        # Exact row-level conservation checks.
        if automated + crew + unallocated != total_demand:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"automated ({automated}) + crew ({crew}) + unallocated ({unallocated}) "
                f"!= total_demand ({total_demand})"
            )
        if hum_alloc + hum_rem != hum_cap:
            raise TaskContractError(
                f"counterfactual CSV row {row_num} ({scenario_name}/{site_id}): "
                f"humanoid_allocated ({hum_alloc}) + humanoid_remaining ({hum_rem}) "
                f"!= humanoid_capacity ({hum_cap})"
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
            if sat_raw != "n/a":
                raise TaskContractError(
                    f"counterfactual CSV row {row_num} PORTFOLIO_TOTAL humanoid_saturated "
                    f"must be 'n/a', got {sat_raw!r}"
                )
            sat_bool: bool | None = None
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
            "automation_fraction": auto_frac,
            "humanoid_capacity_hours": hum_cap,
            "humanoid_allocated_hours": hum_alloc,
            "humanoid_remaining_hours": hum_rem,
            "humanoid_saturated": sat_bool,
            "crew_hours_freed_vs_baseline": crew_freed,
            "unique_longevity_demand_hours": long_demand,
            "unique_longevity_automated_hours": long_auto,
            "unique_longevity_crew_hours": long_crew,
            "unique_longevity_automation_fraction": long_frac,
        }

    # Verify all 3 scenarios and all 9 sites + PORTFOLIO_TOTAL exist, and PORTFOLIO_TOTAL sums match.
    for sc_name in COUNTERFACTUAL_SCENARIO_ORDER:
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
            "humanoid_capacity_hours",
            "humanoid_allocated_hours",
            "humanoid_remaining_hours",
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

    return by_scenario, raw


def _parse_site_summary_v4_csv(
    path: Path,
    declared_sites: list[str],
) -> tuple[dict[str, dict[str, Any]], bytes]:
    """Read and strictly validate examples/settlement-004/allocation/site-summary.csv."""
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
            task_unit_count = int(row["task_unit_count"])
            if task_unit_count < 0:
                raise ValueError("negative task_unit_count")
            total_demand = parse_nonneg_decimal_str(row["total_demand_hours"])
            automated = parse_nonneg_decimal_str(row["automated_hours"])
            crew = parse_nonneg_decimal_str(row["crew_hours"])
            unallocated = parse_nonneg_decimal_str(row["unallocated_hours"])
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
            "automation_fraction": auto_frac,
            "humanoid_hours": humanoid,
            "drone_hours": drone,
            "construction_equipment_hours": ce,
            "fabrication_bay_hours": fab,
            "software_agent_hours": sw,
            "settlement_002_crosscheck_status": _text(
                row["settlement_002_crosscheck_status"],
                f"site-summary row {row_num}.settlement_002_crosscheck_status",
            ),
        }

    if missing := sorted(set(declared_sites) - set(rows_by_site.keys())):
        raise TaskContractError("site-summary CSV missing declared sites: " + ", ".join(missing))
    if extra := sorted(set(rows_by_site.keys()) - set(declared_sites)):
        raise TaskContractError("site-summary CSV contains undeclared sites: " + ", ".join(extra))
    return rows_by_site, raw


def _parse_humanoid_gaps_v4_csv(
    path: Path,
    declared_sites: set[str],
    declared_skills: set[str],
) -> tuple[list[dict[str, Any]], bytes]:
    """Read and strictly validate examples/settlement-004/allocation/humanoid-gaps.csv."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read humanoid-gaps CSV {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskContractError(f"humanoid-gaps CSV {path} is not valid UTF-8: {exc}") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != GAPS_CSV_COLUMNS:
        raise TaskContractError(
            f"humanoid-gaps CSV header mismatch at {path}: expected "
            f"{list(GAPS_CSV_COLUMNS)!r}, got {reader.fieldnames!r}"
        )

    rows: list[dict[str, Any]] = []
    seen_skills: set[str] = set()
    prev_hours: Decimal | None = None

    for idx, row in enumerate(reader, start=1):
        if None in row or any(v is None for v in row.values()):
            raise TaskContractError(f"humanoid-gaps CSV row {idx + 1} has malformed column count")
        try:
            rank = int(row["rank"])
        except ValueError as exc:
            raise TaskContractError(
                f"humanoid-gaps CSV row {idx + 1} invalid rank {row['rank']!r}"
            ) from exc
        if rank != idx:
            raise TaskContractError(
                f"humanoid-gaps CSV row {idx + 1} expected sequential rank {idx}, got {rank}"
            )
        skill_id = _text(row["skill_id"], f"humanoid-gaps row {idx + 1}.skill_id")
        if skill_id not in declared_skills:
            raise TaskContractError(
                f"humanoid-gaps CSV row {idx + 1} undeclared skill_id {skill_id!r}"
            )
        if skill_id in seen_skills:
            raise TaskContractError(f"humanoid-gaps CSV duplicate skill_id {skill_id!r}")
        if skill_id not in CAPABILITY_INCREMENT_SPECS:
            raise TaskContractError(
                f"humanoid-gaps CSV skill_id {skill_id!r} has no matching CAP-INC roadmap spec"
            )
        seen_skills.add(skill_id)

        try:
            hours = parse_nonneg_decimal_str(row["crew_and_unallocated_hours_per_week"])
        except ValueError as exc:
            raise TaskContractError(
                f"humanoid-gaps CSV row {idx + 1} invalid hours: {exc}"
            ) from exc
        if prev_hours is not None and hours > prev_hours:
            raise TaskContractError(
                f"humanoid-gaps CSV rows not sorted descending by hours: {hours} > {prev_hours}"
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
                f"humanoid-gaps CSV row {idx + 1} invalid count field: {exc}"
            ) from exc

        if site_count != len(sites):
            raise TaskContractError(
                f"humanoid-gaps CSV row {idx + 1} ({skill_id}) site_count mismatch"
            )
        if not set(sites).issubset(declared_sites):
            raise TaskContractError(
                f"humanoid-gaps CSV row {idx + 1} ({skill_id}) contains undeclared site"
            )
        if task_count != len(task_ids):
            raise TaskContractError(
                f"humanoid-gaps CSV row {idx + 1} ({skill_id}) task_count mismatch"
            )
        if longevity_count != len(longevity_ids):
            raise TaskContractError(
                f"humanoid-gaps CSV row {idx + 1} ({skill_id}) longevity_linked_task_count mismatch"
            )
        if not set(longevity_ids).issubset(set(task_ids)):
            raise TaskContractError(
                f"humanoid-gaps CSV row {idx + 1} ({skill_id}) longevity tasks not subset of tasks"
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

    if seen_skills != set(CAPABILITY_INCREMENT_SPECS.keys()):
        raise TaskContractError(
            "humanoid-gaps CSV skill set does not match the 6 CAP-INC-01..06 roadmap skills"
        )
    return rows, raw


def _verify_counterfactual_monotonicity_and_parity(
    by_scenario: dict[str, dict[str, dict[str, Any]]],
    site_summary_by_id: dict[str, dict[str, Any]],
    humanoid_cap_by_site: dict[str, Decimal],
    declared_sites: list[str],
) -> None:
    """Enforce exact CSV parity with site-summary/contribution and monotonicity across scenarios."""
    base_map = by_scenario["baseline_r0"]
    same_map = by_scenario["post_cap_inc_same_fleet"]
    relief_map = by_scenario["post_cap_inc_with_fleet_relief"]

    # 1. Exact parity between baseline_r0 rows, site-summary.csv, and operations-contribution.json
    for sid in declared_sites:
        b = base_map[sid]
        ss = site_summary_by_id[sid]
        if b["tier"] != ss["tier"]:
            raise TaskContractError(f"tier mismatch for {sid!r} between CSVs")
        for cf_key, ss_key in (
            ("total_demand_hours", "total_demand_hours"),
            ("automated_hours", "automated_hours"),
            ("crew_hours", "crew_hours"),
            ("unallocated_hours", "unallocated_hours"),
            ("automation_fraction", "automation_fraction"),
            ("humanoid_allocated_hours", "humanoid_hours"),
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

    # 2. Monotonicity across baseline_r0 -> post_cap_inc_same_fleet -> post_cap_inc_with_fleet_relief
    for key in [*declared_sites, "PORTFOLIO_TOTAL"]:
        b = base_map[key]
        s = same_map[key]
        r = relief_map[key]
        if not (b["total_demand_hours"] == s["total_demand_hours"] == r["total_demand_hours"]):
            raise TaskContractError(f"total_demand_hours drifted across scenarios for {key!r}")
        if not (b["automated_hours"] <= s["automated_hours"] <= r["automated_hours"]):
            raise TaskContractError(f"automated_hours not monotonic for {key!r}")
        if not (b["crew_hours"] >= s["crew_hours"] >= r["crew_hours"]):
            raise TaskContractError(f"crew_hours not monotonically non-increasing for {key!r}")
        if not (b["automation_fraction"] <= s["automation_fraction"] <= r["automation_fraction"]):
            raise TaskContractError(f"automation_fraction not monotonic for {key!r}")
        if b["crew_hours_freed_vs_baseline"] != ZERO:
            raise TaskContractError(f"baseline_r0 crew_hours_freed_vs_baseline must be 0 for {key!r}")
        if s["crew_hours_freed_vs_baseline"] != b["crew_hours"] - s["crew_hours"]:
            raise TaskContractError(
                f"same_fleet crew_hours_freed_vs_baseline mismatch for {key!r}"
            )
        if r["crew_hours_freed_vs_baseline"] != b["crew_hours"] - r["crew_hours"]:
            raise TaskContractError(
                f"with_fleet_relief crew_hours_freed_vs_baseline mismatch for {key!r}"
            )
        if not (
            ZERO
            <= s["crew_hours_freed_vs_baseline"]
            <= r["crew_hours_freed_vs_baseline"]
        ):
            raise TaskContractError(f"crew_hours_freed_vs_baseline not monotonic for {key!r}")
        if b["humanoid_capacity_hours"] != s["humanoid_capacity_hours"]:
            raise TaskContractError(
                f"same_fleet changed humanoid_capacity_hours for {key!r}"
            )
        if r["humanoid_capacity_hours"] < s["humanoid_capacity_hours"]:
            raise TaskContractError(
                f"with_fleet_relief lowered humanoid_capacity_hours for {key!r}"
            )
        if not (
            b["unique_longevity_demand_hours"]
            == s["unique_longevity_demand_hours"]
            == r["unique_longevity_demand_hours"]
        ):
            raise TaskContractError(
                f"unique_longevity_demand_hours drifted across scenarios for {key!r}"
            )
        if not (
            b["unique_longevity_automated_hours"]
            <= s["unique_longevity_automated_hours"]
            <= r["unique_longevity_automated_hours"]
        ):
            raise TaskContractError(f"unique_longevity_automated_hours not monotonic for {key!r}")
        if not (
            b["unique_longevity_crew_hours"]
            >= s["unique_longevity_crew_hours"]
            >= r["unique_longevity_crew_hours"]
        ):
            raise TaskContractError(f"unique_longevity_crew_hours not monotonic for {key!r}")


def _scenario_site_snapshot(
    row: dict[str, Any],
    *,
    baseline_row: dict[str, Any],
    s3_floor: Decimal,
    prior_freed: Decimal | None = None,
) -> dict[str, Any]:
    """Serialize one scenario slice for a site row."""
    auto_pct = row["automation_fraction"] * HUNDRED
    base_pct = baseline_row["automation_fraction"] * HUNDRED
    residual_s2 = row["crew_hours"] - s3_floor
    if residual_s2 < ZERO:
        raise TaskContractError(
            f"{row['scenario_name']}/{row['site_id']} crew_hours ({row['crew_hours']}) "
            f"below S3 floor ({s3_floor})"
        )
    out: dict[str, Any] = {
        "automated_hours": fmt_decimal(row["automated_hours"]),
        "automation_fraction": fmt_decimal(row["automation_fraction"]),
        "automation_percent": fmt_decimal(auto_pct),
        "crew_hours": fmt_decimal(row["crew_hours"]),
        "crew_hours_freed_vs_baseline": fmt_decimal(row["crew_hours_freed_vs_baseline"]),
        "humanoid_allocated_hours": fmt_decimal(row["humanoid_allocated_hours"]),
        "humanoid_capacity_hours": fmt_decimal(row["humanoid_capacity_hours"]),
        "humanoid_remaining_hours": fmt_decimal(row["humanoid_remaining_hours"]),
        "humanoid_saturated": bool(row["humanoid_saturated"]),
        "residual_s2_and_below_crew_hours": fmt_decimal(residual_s2),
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
        out["incremental_crew_hours_freed_by_fleet_relief"] = fmt_decimal(
            row["crew_hours_freed_vs_baseline"] - prior_freed
        )
    return out


def _site_impact_note(
    site_id: str,
    *,
    same_sat: bool,
    relief_sat: bool,
    residual_relief_s2: Decimal,
    s3_floor: Decimal,
    s003_build_hours: Decimal,
    freed_same: Decimal,
    freed_relief: Decimal,
) -> str:
    """Return a concise factual summary note for one site."""
    if site_id == "satellite-platform":
        return (
            "Already 100% automated at baseline_r0 (4/4 h/wk on tethered humanoid, "
            "3 h/wk remaining); excluded from CAP-INC hardware kits and fleet relief."
        )
    if site_id == "orbital-station":
        return (
            f"Saturates under post_cap_inc_same_fleet (21/21 h/wk, +{fmt_decimal(freed_same)} h/wk "
            f"freed) and REMAINS SATURATED even after +1 anchored microgravity unit "
            f"(42/42 h/wk, +{fmt_decimal(freed_relief)} h/wk freed), leaving "
            f"{fmt_decimal(residual_relief_s2)} h/wk of <= S2 overflow above its "
            f"{fmt_decimal(s3_floor)} h/wk S3 floor (4.8125 h/wk longevity + 5.5 h/wk non-longevity)."
        )
    if site_id == "deep-space-ship":
        return (
            f"Unlocked comparative_transit_ledger site (21 h/wk baseline) stays unsaturated "
            f"even at same_fleet (18/21 h/wk) and reaches its exact {fmt_decimal(s3_floor)} h/wk "
            f"S3 floor immediately (+{fmt_decimal(freed_same)} h/wk freed). Excluded from "
            f"settlement-003's 373 h roadmap study (optional 45 h onboard/docking kit reference "
            f"across CAP-INC-01/02/03/05)."
        )
    if site_id == "earth-surface-rural-florida":
        return (
            f"Terrestrial field site stays unsaturated at same_fleet (17.5/28 h/wk) and reaches "
            f"its exact {fmt_decimal(s3_floor)} h/wk S3 floor immediately "
            f"(+{fmt_decimal(freed_same)} h/wk freed; {fmt_decimal(s003_build_hours)} h one-time "
            f"roadmap fab build across CAP-INC-01/03/05)."
        )
    if same_sat and not relief_sat:
        return (
            f"Saturates at 100% humanoid utilization under post_cap_inc_same_fleet "
            f"(+{fmt_decimal(freed_same)} h/wk freed); +1 Pocket Pal unit (+42 h/wk) clears "
            f"saturation completely, freeing +{fmt_decimal(freed_relief)} h/wk total and reaching "
            f"the exact {fmt_decimal(s3_floor)} h/wk S3 crew floor ({fmt_decimal(s003_build_hours)} h "
            f"one-time roadmap fab build)."
        )
    return (
        f"Freed +{fmt_decimal(freed_relief)} h/wk against {fmt_decimal(s3_floor)} h/wk S3 floor."
    )


def validate_cap_inc_simulation_impact(document: dict[str, Any]) -> list[str]:
    """Validate a humanoid-cap-inc-simulation-impact/1 document. Returns error strings."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["document must be a JSON object"]

    if document.get("schema") != CAP_INC_IMPACT_SCHEMA:
        errors.append(
            f"schema must be {CAP_INC_IMPACT_SCHEMA!r}, got {document.get('schema')!r}"
        )
    if document.get("scenario_id") != EXPECTED_SCENARIO_V4_ID:
        errors.append(
            f"scenario_id must be {EXPECTED_SCENARIO_V4_ID!r}, got {document.get('scenario_id')!r}"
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

    # 2. Portfolio scenario monotonicity, conservation, and governance flags
    scenarios = document.get("portfolio_scenarios")
    if not isinstance(scenarios, list) or len(scenarios) != 3:
        errors.append("portfolio_scenarios must contain exactly 3 entries")
        return errors

    names = tuple(sc.get("scenario_name") for sc in scenarios if isinstance(sc, dict))
    if names != COUNTERFACTUAL_SCENARIO_ORDER:
        errors.append(
            f"portfolio_scenarios order must be {list(COUNTERFACTUAL_SCENARIO_ORDER)!r}, got {list(names)!r}"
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
            hum_alloc = parse_nonneg_decimal_str(sc["humanoid_allocated_hours"])
            hum_rem = parse_nonneg_decimal_str(sc["humanoid_remaining_hours"])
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
        if s3_floor + res_s2 != crew:
            errors.append(f"{sname}: s3_crew_floor_hours + residual_s2 != crew_hours")
        if long_auto + long_crew != long_dem:
            errors.append(f"{sname}: longevity automated + crew != demand")
        parsed_sc.append(
            {
                "demand": demand,
                "auto": auto,
                "crew": crew,
                "af": af,
                "hum_cap": hum_cap,
                "hum_alloc": hum_alloc,
                "freed": freed,
                "s3_floor": s3_floor,
                "res_s2": res_s2,
                "long_auto": long_auto,
                "long_crew": long_crew,
            }
        )

    b_sc, s_sc, r_sc = parsed_sc
    if not (b_sc["demand"] == s_sc["demand"] == r_sc["demand"]):
        errors.append("portfolio total_demand_hours must be invariant across scenarios")
    if not (b_sc["auto"] <= s_sc["auto"] <= r_sc["auto"]):
        errors.append("portfolio automated_hours must be monotonically non-decreasing")
    if not (b_sc["crew"] >= s_sc["crew"] >= r_sc["crew"]):
        errors.append("portfolio crew_hours must be monotonically non-increasing")
    if not (b_sc["af"] <= s_sc["af"] <= r_sc["af"]):
        errors.append("portfolio automation_fraction must be monotonically non-decreasing")
    if not (ZERO == b_sc["freed"] <= s_sc["freed"] <= r_sc["freed"]):
        errors.append("portfolio crew_hours_freed_vs_baseline must be monotonically non-decreasing")
    if s_sc["freed"] != b_sc["crew"] - s_sc["crew"]:
        errors.append("same_fleet crew_hours_freed_vs_baseline != baseline.crew - same_fleet.crew")
    if r_sc["freed"] != b_sc["crew"] - r_sc["crew"]:
        errors.append("with_fleet_relief crew_hours_freed_vs_baseline != baseline.crew - relief.crew")
    if not (b_sc["long_auto"] <= s_sc["long_auto"] <= r_sc["long_auto"]):
        errors.append("portfolio unique_longevity_automated_hours must be monotonic")

    # 3. Per-site conservation against portfolio_scenarios
    site_impacts = document.get("site_impacts")
    if not isinstance(site_impacts, list) or len(site_impacts) != 9:
        errors.append("site_impacts must contain exactly 9 sites")
    else:
        for sc_idx, sc_name in enumerate(COUNTERFACTUAL_SCENARIO_ORDER):
            site_auto_sum = ZERO
            site_crew_sum = ZERO
            site_hum_cap_sum = ZERO
            site_hum_alloc_sum = ZERO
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
            if site_freed_sum != sc_num["freed"]:
                errors.append(f"{sc_name}: sum(site crew_hours_freed) != portfolio crew_hours_freed")
            if scenarios[sc_idx].get("saturated_site_ids") != sat_sites:
                errors.append(f"{sc_name}: saturated_site_ids mismatch vs site_impacts")
            if scenarios[sc_idx].get("saturated_site_count") != len(sat_sites):
                errors.append(f"{sc_name}: saturated_site_count mismatch")

    # 4. Payback & OCE fab handoff checks
    payback = document.get("simulated_payback_and_oce_fab_handoff")
    if not isinstance(payback, dict):
        errors.append("simulated_payback_and_oce_fab_handoff must be an object")
    else:
        try:
            build_h = parse_nonneg_decimal_str(
                payback["one_time_oce_fab_build_hours_settlement_003_7_site_study"]
            )
            freed_r = parse_nonneg_decimal_str(
                payback["portfolio_crew_hours_freed_per_week_with_fleet_relief"]
            )
            freed_s = parse_nonneg_decimal_str(
                payback["portfolio_crew_hours_freed_per_week_same_fleet"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"payback invalid decimal field: {exc}")
        else:
            if freed_r != r_sc["freed"]:
                errors.append("payback freed_with_fleet_relief != portfolio freed")
            if freed_s != s_sc["freed"]:
                errors.append("payback freed_same_fleet != portfolio freed")
            if freed_r > ZERO:
                expected_ratio = fmt_decimal(build_h / freed_r)
                if payback.get("simulated_payback_weeks_equivalent_with_fleet_relief") != expected_ratio:
                    errors.append(
                        f"payback weeks equivalent with fleet relief must equal {expected_ratio!r}"
                    )
            if freed_s > ZERO:
                expected_same_ratio = fmt_decimal(build_h / freed_s)
                if payback.get("simulated_payback_weeks_equivalent_same_fleet") != expected_same_ratio:
                    errors.append(
                        f"payback weeks equivalent same fleet must equal {expected_same_ratio!r}"
                    )

        handoff = payback.get("oce_fab_handoff")
        if not isinstance(handoff, dict):
            errors.append("oce_fab_handoff must be an object")
        else:
            for flag in ("fabrication_release", "eligible_for_fabrication", "manufacturing_release"):
                if handoff.get(flag) is not False:
                    errors.append(f"oce_fab_handoff.{flag} must be false")
            if handoff.get("part_mass_kg") is not None:
                errors.append("oce_fab_handoff.part_mass_kg must be null")
            if handoff.get("consumable_mass_kg") is not None:
                errors.append("oce_fab_handoff.consumable_mass_kg must be null")

        caveats = payback.get("caveats")
        if not isinstance(caveats, list) or len(caveats) < 3:
            errors.append("simulated_payback_and_oce_fab_handoff.caveats must list explicit caveats")

    return errors


def build_cap_inc_simulation_impact(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    counterfactual_csv_path: Path | None = None,
    gaps_csv_path: Path | None = None,
    site_summary_csv_path: Path | None = None,
    scenario_path: Path | None = None,
    capability_roadmap_path: Path | None = None,
    fleet_relief_path: Path | None = None,
    contribution_path: Path | None = None,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Build and validate canonical humanoid-cap-inc-simulation-impact/1 JSON object."""
    root = Path(repo_root).resolve()
    cf_path = (
        Path(counterfactual_csv_path)
        if counterfactual_csv_path is not None
        else root / DEFAULT_COUNTERFACTUAL_CSV_RELPATH
    )
    gaps_path = (
        Path(gaps_csv_path)
        if gaps_csv_path is not None
        else root / DEFAULT_HUMANOID_GAPS_V4_CSV_RELPATH
    )
    summary_path = (
        Path(site_summary_csv_path)
        if site_summary_csv_path is not None
        else root / DEFAULT_SITE_SUMMARY_V4_CSV_RELPATH
    )
    scen_path = (
        Path(scenario_path)
        if scenario_path is not None
        else root / DEFAULT_SCENARIO_V4_RELPATH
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
    contrib_path = (
        Path(contribution_path)
        if contribution_path is not None
        else root / DEFAULT_OPERATIONS_CONTRIBUTION_V4_RELPATH
    )
    prof_path = (
        Path(profile_path)
        if profile_path is not None
        else root / DEFAULT_PROFILE_RELPATH
    )

    # 1. Load & validate settlement-004 scenario and Pocket Pal profile
    try:
        scenario, scenario_sha = load_scenario(scen_path)
        scenario_bytes = len(scen_path.read_bytes())
    except (OSError, OperationsError) as exc:
        raise TaskContractError(f"invalid settlement-004 scenario {scen_path}: {exc}") from exc
    if (
        scenario.get("schema") != SCENARIO_V4_SCHEMA
        or scenario.get("scenario_id") != EXPECTED_SCENARIO_V4_ID
    ):
        raise TaskContractError(
            f"expected {SCENARIO_V4_SCHEMA} / {EXPECTED_SCENARIO_V4_ID} at {scen_path}"
        )

    declared_sites = [site["site_id"] for site in scenario["sites"]]
    declared_site_set = set(declared_sites)
    declared_skills = {skill["skill_id"] for skill in scenario["skills"]}

    profile, _ = _load_json_object(prof_path, "Pocket Pal robot profile")
    _validate_pocket_pal_profile(profile)

    # 2. Load & validate settlement-003 capability roadmap, settlement-004 fleet-relief,
    #    and settlement-004 operations-contribution.
    roadmap, roadmap_sha = _load_json_object(roadmap_path, "settlement-003 capability roadmap")
    roadmap_bytes = len(roadmap_path.read_bytes())
    roadmap_errors = validate_capability_roadmap(roadmap)
    if roadmap_errors:
        raise TaskContractError(
            "invalid settlement-003 capability roadmap: " + "; ".join(roadmap_errors)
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
    if fleet_relief.get("scenario_sha256") != scenario_sha:
        raise TaskContractError(
            f"fleet-relief analysis scenario_sha256 mismatch: expected {scenario_sha}, "
            f"got {fleet_relief.get('scenario_sha256')!r}"
        )

    contrib, contrib_sha = _load_json_object(
        contrib_path, "settlement-004 operations contribution"
    )
    contrib_bytes = len(contrib_path.read_bytes())
    contrib_errors = validate_contribution(contrib, scenario, scenario_sha, repo_root=root)
    if contrib_errors:
        raise TaskContractError(
            "invalid settlement-004 operations contribution: " + "; ".join(contrib_errors)
        )

    humanoid_cap_by_site: dict[str, Decimal] = {}
    for cap in _list(contrib.get("capabilities"), "contribution.capabilities"):
        cap_obj = _object(cap, "capability")
        if cap_obj.get("performer_class") == "humanoid":
            for sid in _list(cap_obj.get("site_ids"), "capability.site_ids"):
                humanoid_cap_by_site[str(sid)] = humanoid_cap_by_site.get(str(sid), ZERO) + Decimal(
                    str(cap_obj["hours_per_week"])
                )

    # 3. Parse & cross-validate the 3 frozen Phase 3 CSVs
    by_scenario, cf_raw = _parse_counterfactual_csv(cf_path, declared_sites)
    site_summary_by_id, summary_raw = _parse_site_summary_v4_csv(summary_path, declared_sites)
    gap_rows, gaps_raw = _parse_humanoid_gaps_v4_csv(gaps_path, declared_site_set, declared_skills)

    _verify_counterfactual_monotonicity_and_parity(
        by_scenario, site_summary_by_id, humanoid_cap_by_site, declared_sites
    )

    cf_sha = sha256_bytes(cf_raw)
    gaps_sha = sha256_bytes(gaps_raw)
    summary_sha = sha256_bytes(summary_raw)

    # 4. Reconcile settlement-004 humanoid gaps, multi-skill overlaps, unique <= S2 ceiling,
    #    and exact S3 crew floor per site.
    non_disjoint_gap_sum = sum(
        (r["crew_and_unallocated_hours_per_week"] for r in gap_rows), ZERO
    )
    overlap_total = sum(
        (entry["overlap_hours_per_week"] for entry in SETTLEMENT_004_OVERLAPPING_MULTI_SKILL_TASKS),
        ZERO,
    )
    unique_s2_ceiling = non_disjoint_gap_sum - overlap_total
    if unique_s2_ceiling != PORTFOLIO_UNIQUE_S2_CEILING_HOURS_PER_WEEK:
        raise TaskContractError(
            f"reconciled settlement-004 unique <= S2 ceiling ({unique_s2_ceiling}) != "
            f"expected {PORTFOLIO_UNIQUE_S2_CEILING_HOURS_PER_WEEK}"
        )

    base_pt = by_scenario["baseline_r0"]["PORTFOLIO_TOTAL"]
    same_pt = by_scenario["post_cap_inc_same_fleet"]["PORTFOLIO_TOTAL"]
    relief_pt = by_scenario["post_cap_inc_with_fleet_relief"]["PORTFOLIO_TOTAL"]

    portfolio_s3_floor = base_pt["crew_hours"] + base_pt["unallocated_hours"] - unique_s2_ceiling
    if portfolio_s3_floor != PORTFOLIO_S3_FLOOR_HOURS_PER_WEEK:
        raise TaskContractError(
            f"derived portfolio S3 floor ({portfolio_s3_floor}) != expected "
            f"{PORTFOLIO_S3_FLOOR_HOURS_PER_WEEK}"
        )

    # Derive exact S3 floor per site purely by conservation:
    # - Every unsaturated site under post_cap_inc_with_fleet_relief reaches its exact S3 floor.
    # - The single saturated site (orbital-station) gets the exact conservation remainder.
    relief_map = by_scenario["post_cap_inc_with_fleet_relief"]
    saturated_relief_sites = [
        sid for sid in declared_sites if relief_map[sid]["humanoid_saturated"] is True
    ]
    if tuple(saturated_relief_sites) != EXPECTED_WITH_FLEET_RELIEF_SATURATED_SITES:
        raise TaskContractError(
            f"expected post_cap_inc_with_fleet_relief saturated sites "
            f"{list(EXPECTED_WITH_FLEET_RELIEF_SATURATED_SITES)!r}, got {saturated_relief_sites!r}"
        )
    s3_floor_by_site: dict[str, Decimal] = {}
    unsaturated_s3_sum = ZERO
    for sid in declared_sites:
        if relief_map[sid]["humanoid_saturated"] is False:
            s3_floor_by_site[sid] = relief_map[sid]["crew_hours"]
            unsaturated_s3_sum += relief_map[sid]["crew_hours"]
    orbital_s3_floor = portfolio_s3_floor - unsaturated_s3_sum
    if orbital_s3_floor < ZERO:
        raise TaskContractError("derived negative S3 floor on orbital-station")
    s3_floor_by_site["orbital-station"] = orbital_s3_floor

    # 5. Cross-reference settlement-003 capability roadmap (373 h one-time OCE fab build)
    roadmap_by_skill = {
        inc["target_skills"][0]: inc for inc in roadmap["capability_increments"]
    }
    roadmap_by_site = {
        row["site_id"]: row for row in roadmap["fab_bay_coupling_summary"]["by_site"]
    }
    one_time_build_hours = Decimal(
        roadmap["fab_bay_coupling_summary"]["totals"][
            "total_roadmap_fabrication_bay_hours_across_sites"
        ]
    )

    # Build ranked CAP-INC-01..06 evolution table (settlement-003 -> settlement-004)
    ranked_increments: list[dict[str, Any]] = []
    deep_space_kit_fab_hours = ZERO
    deep_space_applicable_increments: list[str] = []
    for row in gap_rows:
        skill_id = row["skill_id"]
        inc = roadmap_by_skill[skill_id]
        s003_gap_h = Decimal(inc["crew_hours_freed_per_week"])
        s004_gap_h = row["crew_and_unallocated_hours_per_week"]
        fab_per_site = Decimal(inc["fabrication_bay_hours_per_site"])
        dss_applicable = "deep-space-ship" in row["sites"]
        if dss_applicable:
            deep_space_kit_fab_hours += fab_per_site
            deep_space_applicable_increments.append(inc["increment_id"])
        ranked_increments.append(
            {
                "rank": row["rank"],
                "increment_id": inc["increment_id"],
                "skill_id": skill_id,
                "title": inc["title"],
                "settlement_003_gap_hours_per_week": fmt_decimal(s003_gap_h),
                "settlement_004_gap_hours_per_week": fmt_decimal(s004_gap_h),
                "delta_hours_from_deep_space_ship": fmt_decimal(s004_gap_h - s003_gap_h),
                "site_count": row["site_count"],
                "sites": row["sites"],
                "task_count": row["task_count"],
                "task_ids": row["task_ids"],
                "longevity_linked_task_count": row["longevity_linked_task_count"],
                "longevity_linked_task_ids": row["longevity_linked_task_ids"],
                "roadmap_fab_hours_per_site": fmt_decimal(fab_per_site),
                "settlement_003_total_fab_hours": inc["total_fabrication_bay_hours"],
                "deep_space_ship_applicable": dss_applicable,
                "readiness": HUMANOID_READINESS,
                "simulation_only": True,
                "physical_operation_authorized": False,
                "sterile_fluid_path": False,
                "manufacturing_release": False,
                "fabrication_release": False,
                "eligible_for_fabrication": False,
            }
        )

    # 6. Build portfolio_scenarios array (exact 3-stage lift)
    portfolio_scenarios: list[dict[str, Any]] = []
    prior_freed_pt = ZERO
    for sc_name in COUNTERFACTUAL_SCENARIO_ORDER:
        pt = by_scenario[sc_name]["PORTFOLIO_TOTAL"]
        sat_sites = [
            sid
            for sid in declared_sites
            if by_scenario[sc_name][sid]["humanoid_saturated"] is True
        ]
        auto_pct = pt["automation_fraction"] * HUNDRED
        base_pct = base_pt["automation_fraction"] * HUNDRED
        residual_s2 = pt["crew_hours"] - portfolio_s3_floor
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
                "description": SCENARIO_DESCRIPTIONS[sc_name],
                "total_demand_hours": fmt_decimal(pt["total_demand_hours"]),
                "automated_hours": fmt_decimal(pt["automated_hours"]),
                "crew_hours": fmt_decimal(pt["crew_hours"]),
                "unallocated_hours": fmt_decimal(pt["unallocated_hours"]),
                "automation_fraction": fmt_decimal(pt["automation_fraction"]),
                "automation_percent": fmt_decimal(auto_pct),
                "automation_lift_percentage_points_vs_baseline": fmt_decimal(auto_pct - base_pct),
                "humanoid_capacity_hours": fmt_decimal(pt["humanoid_capacity_hours"]),
                "humanoid_allocated_hours": fmt_decimal(pt["humanoid_allocated_hours"]),
                "humanoid_remaining_hours": fmt_decimal(pt["humanoid_remaining_hours"]),
                "humanoid_utilization_fraction": fmt_decimal(hum_util),
                "crew_hours_freed_vs_baseline": fmt_decimal(pt["crew_hours_freed_vs_baseline"]),
                "incremental_crew_hours_freed_vs_prior_stage": fmt_decimal(inc_freed),
                "s3_crew_floor_hours": fmt_decimal(portfolio_s3_floor),
                "residual_s2_and_below_crew_hours": fmt_decimal(residual_s2),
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

    same_sat_sites = portfolio_scenarios[1]["saturated_site_ids"]
    if tuple(same_sat_sites) != EXPECTED_SAME_FLEET_SATURATED_SITES:
        raise TaskContractError(
            f"expected post_cap_inc_same_fleet saturated sites "
            f"{list(EXPECTED_SAME_FLEET_SATURATED_SITES)!r}, got {same_sat_sites!r}"
        )

    # 7. Build per-site impact comparison & per-site payback table
    site_impacts: list[dict[str, Any]] = []
    per_site_payback: list[dict[str, Any]] = []
    phase3_fab_by_site: list[dict[str, Any]] = []
    total_fleet_relief_added_hours = ZERO

    for sid in declared_sites:
        b = by_scenario["baseline_r0"][sid]
        s = by_scenario["post_cap_inc_same_fleet"][sid]
        r = by_scenario["post_cap_inc_with_fleet_relief"][sid]
        ss = site_summary_by_id[sid]
        rm_site = roadmap_by_site[sid]
        s3_floor = s3_floor_by_site[sid]
        s003_build_h = Decimal(rm_site["roadmap_one_time_fabrication_bay_hours"])
        relief_added_h = r["humanoid_capacity_hours"] - b["humanoid_capacity_hours"]
        total_fleet_relief_added_hours += relief_added_h

        same_sat = bool(s["humanoid_saturated"])
        relief_sat = bool(r["humanoid_saturated"])
        residual_relief_s2 = r["crew_hours"] - s3_floor

        if b["automation_fraction"] == Decimal("1"):
            sat_transition = "fully_automated_baseline"
        elif same_sat and relief_sat:
            sat_transition = "unsaturated -> saturated -> still_saturated_with_overflow"
        elif same_sat and not relief_sat:
            sat_transition = "unsaturated -> saturated -> cleared_to_s3_floor"
        else:
            sat_transition = "unsaturated -> unsaturated -> cleared_to_s3_floor"

        freed_same = s["crew_hours_freed_vs_baseline"]
        freed_relief = r["crew_hours_freed_vs_baseline"]
        site_payback_relief: str | None = (
            fmt_decimal(s003_build_h / freed_relief)
            if (s003_build_h > ZERO and freed_relief > ZERO)
            else None
        )
        site_payback_same: str | None = (
            fmt_decimal(s003_build_h / freed_same)
            if (s003_build_h > ZERO and freed_same > ZERO)
            else None
        )

        site_impacts.append(
            {
                "site_id": sid,
                "tier": ss["tier"],
                "task_unit_count": ss["task_unit_count"],
                "total_demand_hours": fmt_decimal(b["total_demand_hours"]),
                "settlement_002_crosscheck_status": ss["settlement_002_crosscheck_status"],
                "s3_crew_floor_hours": fmt_decimal(s3_floor),
                "baseline_s2_and_below_crew_hours": fmt_decimal(b["crew_hours"] - s3_floor),
                "fleet_relief_added_humanoid_hours_per_week": fmt_decimal(relief_added_h),
                "settlement_003_roadmap_one_time_fab_hours": fmt_decimal(s003_build_h),
                "baseline_r0": _scenario_site_snapshot(
                    b, baseline_row=b, s3_floor=s3_floor
                ),
                "post_cap_inc_same_fleet": _scenario_site_snapshot(
                    s, baseline_row=b, s3_floor=s3_floor
                ),
                "post_cap_inc_with_fleet_relief": _scenario_site_snapshot(
                    r,
                    baseline_row=b,
                    s3_floor=s3_floor,
                    prior_freed=freed_same,
                ),
                "saturation_transition": sat_transition,
                "site_payback_weeks_equivalent_same_fleet": site_payback_same,
                "site_payback_weeks_equivalent_with_fleet_relief": site_payback_relief,
                "notes": _site_impact_note(
                    sid,
                    same_sat=same_sat,
                    relief_sat=relief_sat,
                    residual_relief_s2=residual_relief_s2,
                    s3_floor=s3_floor,
                    s003_build_hours=s003_build_h,
                    freed_same=freed_same,
                    freed_relief=freed_relief,
                ),
            }
        )

        # Single-site payback summary row
        kit_h = deep_space_kit_fab_hours if sid == "deep-space-ship" else s003_build_h
        per_site_payback.append(
            {
                "site_id": sid,
                "tier": ss["tier"],
                "one_time_fab_hours_basis": (
                    "optional_deep_space_kit_reference"
                    if sid == "deep-space-ship"
                    else (
                        "settlement_003_roadmap"
                        if s003_build_h > ZERO
                        else "none_excluded"
                    )
                ),
                "one_time_fab_hours": fmt_decimal(kit_h),
                "crew_hours_freed_same_fleet": fmt_decimal(freed_same),
                "crew_hours_freed_with_fleet_relief": fmt_decimal(freed_relief),
                "payback_weeks_equivalent_same_fleet": (
                    fmt_decimal(kit_h / freed_same) if (kit_h > ZERO and freed_same > ZERO) else None
                ),
                "payback_weeks_equivalent_with_fleet_relief": (
                    fmt_decimal(kit_h / freed_relief)
                    if (kit_h > ZERO and freed_relief > ZERO)
                    else None
                ),
            }
        )

        # Phase 3 settlement-004 fab-bay allocation vs OCE capacity headroom
        oce_cap = (
            DEEP_SPACE_OCE_FAB_CAPACITY_HOURS_PER_WEEK
            if sid == "deep-space-ship"
            else Decimal(rm_site["oce_fabrication_bay_weekly_capacity_hours"])
        )
        s004_fab = ss["fabrication_bay_hours"]
        rem_fab = oce_cap - s004_fab
        if rem_fab < ZERO:
            raise TaskContractError(
                f"site {sid!r} settlement-004 fab_bay_hours ({s004_fab}) exceeds OCE cap ({oce_cap})"
            )
        phase3_fab_by_site.append(
            {
                "site_id": sid,
                "oce_fab_weekly_capacity_hours": fmt_decimal(oce_cap),
                "settlement_004_phase3_allocated_fab_hours_per_week": fmt_decimal(s004_fab),
                "remaining_weekly_fab_headroom_hours": fmt_decimal(rem_fab),
                "one_time_cap_inc_build_hours": fmt_decimal(s003_build_h),
                "weeks_to_build_at_full_site_headroom": (
                    fmt_decimal(s003_build_h / rem_fab)
                    if (s003_build_h > ZERO and rem_fab > ZERO)
                    else None
                ),
            }
        )

    # 8. Orbital-station residual overflow & fleet-relief cross-reference
    orb_base = by_scenario["baseline_r0"]["orbital-station"]
    orb_relief = by_scenario["post_cap_inc_with_fleet_relief"]["orbital-station"]
    orb_s3 = s3_floor_by_site["orbital-station"]
    orb_overflow = orb_relief["crew_hours"] - orb_s3
    orb_longevity_overflow = (
        orb_relief["unique_longevity_crew_hours"] - ORBITAL_STATION_LONGEVITY_S3_FLOOR_HOURS_PER_WEEK
    )
    orb_non_longevity_overflow = orb_overflow - orb_longevity_overflow
    if orb_overflow != relief_pt["crew_hours"] - portfolio_s3_floor:
        raise TaskContractError(
            "orbital-station residual <= S2 overflow does not reconcile to portfolio overflow"
        )

    pinched_by_site = {p["site_id"]: p for p in fleet_relief["pinched_sites"]}
    earth_opt_b = pinched_by_site["earth-subsurface"]["relief_options"][
        "option_b_add_one_pocket_pal_unit"
    ]
    orb_opt_b = pinched_by_site["orbital-station"]["relief_options"][
        "option_b_add_one_pocket_pal_unit"
    ]
    ship_unit = fleet_relief["deep_space_ship_unit"]

    # 9. Payback ratios (synthetic R0 bookkeeping)
    freed_same_pt = same_pt["crew_hours_freed_vs_baseline"]
    freed_relief_pt = relief_pt["crew_hours_freed_vs_baseline"]
    payback_with_relief = one_time_build_hours / freed_relief_pt
    payback_same_fleet = one_time_build_hours / freed_same_pt
    extended_build_with_ship = one_time_build_hours + deep_space_kit_fab_hours
    payback_with_ship_ref = extended_build_with_ship / freed_relief_pt

    s004_total_fab_allocated = sum(
        (site_summary_by_id[sid]["fabrication_bay_hours"] for sid in declared_sites), ZERO
    )
    rm_totals = roadmap["fab_bay_coupling_summary"]["totals"]

    document: dict[str, Any] = {
        "schema": CAP_INC_IMPACT_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "platform_id": profile["id"],
        "platform_stage": profile["stage"],
        "generated_by": DEFAULT_GENERATED_BY_IMPACT,
        "disclaimer": (
            "AI-assisted personal hobby and learning counterfactual CAP-INC simulation "
            "impact and OCE fabrication handoff analysis for settlement-004 "
            "(humanoid-robotics). Quantifies the frozen Phase 3 counterfactual replay "
            "from habitat-resource-sandbox (commit 6bc04917) against the 373 h "
            "settlement-003 CAP-INC-01..06 roadmap and settlement-004 fleet-relief trade "
            "study. ALL scenarios, capability lifts, fleet-relief pools, and simulated "
            "payback ratios (~1.11 weeks equivalent = 373 / 334.875 once fabricated and "
            "verified) are strictly synthetic R0 bookkeeping excluding unmodeled R1-R5 "
            "qualification, bench/contact testing, hardware/feedstock masses, shared-bus "
            "energy expansion, and bio-containment certification. readiness=R0, "
            "simulation_only=true, counterfactual_simulation_only=true, "
            "physical_operation_authorized=false, sterile_fluid_path=false, "
            "manufacturing_release=false, fabrication_release=false, "
            "eligible_for_fabrication=false, physical_flight_ready=false, "
            "habitability_assessed=false, sustainability=not_assessed, and "
            "BG-001..015 remain UNRESOLVED."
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
            "hub_allocation_commit": HUB_ALLOCATION_V4_COMMIT,
            "counterfactual_cap_inc_csv": {
                "path": DEFAULT_COUNTERFACTUAL_CSV_RELPATH,
                "bytes": len(cf_raw),
                "sha256": cf_sha,
            },
            "humanoid_gaps_csv": {
                "path": DEFAULT_HUMANOID_GAPS_V4_CSV_RELPATH,
                "bytes": len(gaps_raw),
                "sha256": gaps_sha,
            },
            "site_summary_csv": {
                "path": DEFAULT_SITE_SUMMARY_V4_CSV_RELPATH,
                "bytes": len(summary_raw),
                "sha256": summary_sha,
            },
            "scenario_json": {
                "path": DEFAULT_SCENARIO_V4_RELPATH,
                "bytes": scenario_bytes,
                "sha256": scenario_sha,
            },
            "settlement_003_capability_roadmap_json": {
                "path": DEFAULT_CAPABILITY_ROADMAP_RELPATH,
                "bytes": roadmap_bytes,
                "sha256": roadmap_sha,
            },
            "fleet_relief_analysis_json": {
                "path": DEFAULT_FLEET_RELIEF_RELPATH,
                "bytes": relief_bytes,
                "sha256": relief_sha,
            },
            "operations_contribution_json": {
                "path": DEFAULT_OPERATIONS_CONTRIBUTION_V4_RELPATH,
                "bytes": contrib_bytes,
                "sha256": contrib_sha,
            },
        },
        "portfolio_scenarios": portfolio_scenarios,
        "site_impacts": site_impacts,
        "saturation_and_overflow_findings": {
            "same_fleet_bottleneck": {
                "saturated_site_count": len(same_sat_sites),
                "saturated_site_ids": list(same_sat_sites),
                "unsaturated_site_ids": [
                    sid for sid in declared_sites if sid not in same_sat_sites
                ],
                "portfolio_humanoid_allocated_hours": fmt_decimal(
                    same_pt["humanoid_allocated_hours"]
                ),
                "portfolio_humanoid_capacity_hours": fmt_decimal(
                    same_pt["humanoid_capacity_hours"]
                ),
                "remaining_idle_humanoid_hours_on_unsaturated_sites": fmt_decimal(
                    same_pt["humanoid_remaining_hours"]
                ),
                "crew_hours_freed_vs_baseline": fmt_decimal(freed_same_pt),
                "crew_hours_blocked_by_same_fleet_saturation": fmt_decimal(
                    same_pt["crew_hours"] - portfolio_s3_floor
                ),
                "finding": (
                    "Unlocking CAP-INC-01..06 without expanding the R0 humanoid fleet "
                    "immediately saturates all 6 crewed enclosed habitats (earth-subsurface, "
                    "moon-subsurface, mars-subsurface, earth-underwater, orbital-station, "
                    "sky-island) at 100% humanoid utilization (283.88001 / 300.38001 h/wk "
                    "portfolio-wide, leaving 16.5 h/wk stranded on unsaturated satellite-platform, "
                    "earth-surface-rural-florida, and deep-space-ship). Skill unlocks alone free "
                    "+233.88001 crew h/wk (44.0568% -> 69.7274% auto), leaving 111.30749 h/wk "
                    "of <= S2 work blocked on crew by fleet capacity."
                ),
            },
            "with_fleet_relief_residual_overflow": {
                "fleet_relief_added_humanoid_hours_portfolio": fmt_decimal(
                    total_fleet_relief_added_hours
                ),
                "portfolio_humanoid_allocated_hours": fmt_decimal(
                    relief_pt["humanoid_allocated_hours"]
                ),
                "portfolio_humanoid_capacity_hours": fmt_decimal(
                    relief_pt["humanoid_capacity_hours"]
                ),
                "portfolio_crew_hours_freed_vs_baseline": fmt_decimal(freed_relief_pt),
                "incremental_crew_hours_freed_by_fleet_relief": fmt_decimal(
                    freed_relief_pt - freed_same_pt
                ),
                "portfolio_s3_crew_floor_hours": fmt_decimal(portfolio_s3_floor),
                "portfolio_post_relief_crew_hours": fmt_decimal(relief_pt["crew_hours"]),
                "portfolio_residual_s2_overflow_hours": fmt_decimal(orb_overflow),
                "sites_reaching_exact_s3_floor_count": len(declared_sites) - 1,
                "sites_reaching_exact_s3_floor_ids": [
                    sid for sid in declared_sites if sid != "orbital-station"
                ],
                "remaining_saturated_site_ids": list(saturated_relief_sites),
                "orbital_station_spotlight": {
                    "site_id": "orbital-station",
                    "tier": site_summary_by_id["orbital-station"]["tier"],
                    "baseline_humanoid_capacity_hours": fmt_decimal(
                        orb_base["humanoid_capacity_hours"]
                    ),
                    "fleet_relief_added_hours": fmt_decimal(
                        orb_relief["humanoid_capacity_hours"] - orb_base["humanoid_capacity_hours"]
                    ),
                    "post_relief_humanoid_capacity_hours": fmt_decimal(
                        orb_relief["humanoid_capacity_hours"]
                    ),
                    "post_relief_humanoid_allocated_hours": fmt_decimal(
                        orb_relief["humanoid_allocated_hours"]
                    ),
                    "post_relief_humanoid_saturated": True,
                    "post_relief_crew_hours": fmt_decimal(orb_relief["crew_hours"]),
                    "s3_crew_floor_hours": fmt_decimal(orb_s3),
                    "residual_s2_and_below_overflow_hours": fmt_decimal(orb_overflow),
                    "residual_s2_longevity_overflow_hours": fmt_decimal(orb_longevity_overflow),
                    "residual_s2_non_longevity_overflow_hours": fmt_decimal(
                        orb_non_longevity_overflow
                    ),
                    "additional_anchored_units_needed_to_clear_overflow": 1,
                    "additional_humanoid_hours_needed_minimum": fmt_decimal(orb_overflow),
                    "fleet_relief_option_b_unit_charging_kwh_per_week": orb_opt_b[
                        "additional_electrical_charging_kwh_per_week"
                    ],
                    "fleet_relief_option_b_unit_spares_fab_hours_per_week": orb_opt_b[
                        "additional_spares_fabrication_bay_hours_per_week"
                    ],
                    "note": (
                        "Adding +1 Pocket Pal unit (+42 h/wk gravity / +21 h/wk microgravity) "
                        "clears saturation on 5 of the 6 bottlenecked enclosed habitats and brings "
                        "8 of 9 portfolio sites down to their exact irreducible S3_crew_judgement_only "
                        "floor. ONLY orbital-station remains saturated (42/42 h/wk), carrying the "
                        "entire 10.3125 h/wk portfolio residual <= S2 overflow above the 164.5 h/wk "
                        "S3 floor (32.8125 crew h/wk vs. 22.5 h/wk S3 floor = 4.8125 h/wk longevity + "
                        "5.5 h/wk non-longevity). Clearing it in simulation would require a 3rd "
                        "anchored microgravity unit (+21 h/wk, +42 kWh/wk) or +10.3125 h/wk duty-cycle "
                        "extension, subject to orbital-station's settlement-002 shared electrical bus "
                        "deficit (104 vs. 318.036569 kWh/day) and rack mass/volume limits."
                    ),
                },
            },
        },
        "gap_evolution_and_cap_inc_mapping": {
            "settlement_003_unique_s2_ceiling_hours": roadmap["portfolio_gap_summary"][
                "unique_s2_and_below_crew_hours_ceiling_per_week"
            ],
            "settlement_004_unique_s2_ceiling_hours": fmt_decimal(unique_s2_ceiling),
            "delta_unique_s2_ceiling_from_deep_space_ship": fmt_decimal(
                unique_s2_ceiling
                - Decimal(
                    roadmap["portfolio_gap_summary"][
                        "unique_s2_and_below_crew_hours_ceiling_per_week"
                    ]
                )
            ),
            "settlement_004_non_disjoint_skill_sum_hours": fmt_decimal(non_disjoint_gap_sum),
            "settlement_004_multi_skill_overlap_hours": fmt_decimal(overlap_total),
            "settlement_004_s3_crew_floor_hours": fmt_decimal(portfolio_s3_floor),
            "overlapping_multi_skill_tasks": [
                {
                    "task_id": entry["task_id"],
                    "missing_skills": list(entry["missing_skills"]),
                    "increment_ids": list(entry["increment_ids"]),
                    "site_count": entry["site_count"],
                    "overlap_hours_per_week": fmt_decimal(entry["overlap_hours_per_week"]),
                    "note": entry["note"],
                }
                for entry in SETTLEMENT_004_OVERLAPPING_MULTI_SKILL_TASKS
            ],
            "ranked_increments": ranked_increments,
        },
        "simulated_payback_and_oce_fab_handoff": {
            "status": "synthetic_r0_bookkeeping_only",
            "one_time_oce_fab_build_hours_settlement_003_7_site_study": fmt_decimal(
                one_time_build_hours
            ),
            "deep_space_ship_optional_kit_fab_hours_reference": fmt_decimal(
                deep_space_kit_fab_hours
            ),
            "deep_space_ship_applicable_increment_ids": deep_space_applicable_increments,
            "extended_8_site_fab_build_hours_reference": fmt_decimal(extended_build_with_ship),
            "portfolio_crew_hours_freed_per_week_same_fleet": fmt_decimal(freed_same_pt),
            "portfolio_crew_hours_freed_per_week_with_fleet_relief": fmt_decimal(freed_relief_pt),
            "simulated_payback_weeks_equivalent_with_fleet_relief": fmt_decimal(
                payback_with_relief
            ),
            "simulated_payback_weeks_equivalent_same_fleet": fmt_decimal(payback_same_fleet),
            "simulated_payback_weeks_equivalent_with_deep_space_kit_reference": fmt_decimal(
                payback_with_ship_ref
            ),
            "per_site_single_habitat_payback": per_site_payback,
            "fleet_relief_coupling_reference": {
                "source_ref": DEFAULT_FLEET_RELIEF_RELPATH,
                "earth_subsurface_option_b_added_hours_per_week": earth_opt_b[
                    "added_robot_hours_per_week"
                ],
                "earth_subsurface_option_b_charging_kwh_per_week": earth_opt_b[
                    "additional_electrical_charging_kwh_per_week"
                ],
                "earth_subsurface_option_b_spares_fab_hours_per_week": earth_opt_b[
                    "additional_spares_fabrication_bay_hours_per_week"
                ],
                "orbital_station_option_b_added_hours_per_week": orb_opt_b[
                    "added_robot_hours_per_week"
                ],
                "orbital_station_option_b_charging_kwh_per_week": orb_opt_b[
                    "additional_electrical_charging_kwh_per_week"
                ],
                "orbital_station_option_b_spares_fab_hours_per_week": orb_opt_b[
                    "additional_spares_fabrication_bay_hours_per_week"
                ],
                "deep_space_ship_baseline_duty_pool_hours": ship_unit["weekly_duty_pool_hours"],
                "deep_space_ship_charging_kwh_per_week": ship_unit[
                    "electrical_charging_kwh_per_week"
                ],
                "deep_space_ship_onboard_additive_spares_hours_per_week": ship_unit[
                    "onboard_additive_spares_hours_per_week"
                ],
                "portfolio_counterfactual_fleet_relief_added_hours_per_week": fmt_decimal(
                    total_fleet_relief_added_hours
                ),
            },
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
                "by_process_hours_across_7_roadmap_sites": dict(
                    rm_totals["by_process_hours_across_sites"]
                ),
                "by_oce_slot_category_hours_across_7_roadmap_sites": dict(
                    rm_totals["by_oce_slot_category_hours_across_sites"]
                ),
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
                "settlement_004_total_phase3_allocated_fab_hours_per_week": fmt_decimal(
                    s004_total_fab_allocated
                ),
                "settlement_004_phase3_fab_headroom_by_site": phase3_fab_by_site,
                "recommended_r1_study_phasing": [
                    (
                        "Phase A (highest lift, non-sterile): CAP-INC-01 (instrument_operation, "
                        "98 h across 7 sites) + CAP-INC-03 (planting_harvesting, 70 h) + "
                        "CAP-INC-05 (irrigation_maintenance, 49 h) + CAP-INC-04 "
                        "(data_review_evidence, 0 fab h S2-to-S0 software triage boundary)."
                    ),
                    (
                        "Phase B (inert fluid coupling + fleet sizing): CAP-INC-02 "
                        "(liquid_handling, 84 h across 6 enclosed sites, sterile_fluid_path=false) "
                        "paired with +1 Pocket Pal fleet relief and shared-bus electrical generation "
                        "headroom so enclosed habitats do not immediately saturate."
                    ),
                    (
                        "Phase C (highest governance barrier): CAP-INC-06 (sterile_technique, "
                        "72 h across 6 enclosed sites) gated behind independent aseptic barrier, "
                        "sterilization, particulate, and wet-lab authority sign-off "
                        "(sterile_fluid_path=false until independently verified)."
                    ),
                ],
            },
            "caveats": [
                (
                    "Synthetic R0 bookkeeping only: the ~1.11 weeks equivalent payback ratio "
                    "(373 one-time OCE fab-bay hours / 334.875 crew h/wk freed = 1.113848 weeks "
                    "with fleet relief; 1.594835 weeks at same fleet) measures workshop machining/"
                    "printing hours per weekly crew hour freed ONLY AFTER end-effectors and "
                    "extra humanoid units are fabricated, integrated, and verified."
                ),
                (
                    "Excludes unmodeled R1-R5 qualification, engineering, and testing effort: "
                    "whole-body contact/reach simulation (checked_poses == 0), benchtop force/"
                    "leak/E-stop verification, software safety assurance, reliability growth, "
                    "and human-authority sign-off on BG-001..015 (all UNRESOLVED)."
                ),
                (
                    "Excludes unmodeled hardware, feedstock, tooling, and consumable masses "
                    "(part_mass_kg=null, consumable_mass_kg=null, not_assessed) as well as "
                    "shared electrical bus charging expansion (+294 h/wk fleet relief across "
                    "8 active sites) and recurring wear-part spares fabrication for added units."
                ),
                (
                    "Excludes bio-containment and aseptic qualification for CAP-INC-02 and "
                    "CAP-INC-06 (sterile_fluid_path=false) and formal human-review sign-off "
                    "required before approving CAP-INC-04's S2-to-S0 triage boundary."
                ),
                (
                    "Comparative-site aggregation caveat: the 373 h roadmap study sum and "
                    "334.875 h/wk portfolio sum aggregate comparative alternative habitats that "
                    "are not concurrent multi-planet deployments; single-habitat equivalents "
                    "range from 0.846011 wk (earth-subsurface: 57 / 67.375) to 1.795276 wk "
                    "(orbital-station: 57 / 31.75), plus 3 wk optional kit reference on "
                    "deep-space-ship (45 / 15)."
                ),
            ],
        },
        "gates": [
            (
                "BG-001..015 remain UNRESOLVED (human authority required; "
                "construction_authorized=false, physical_operation_authorized=false)."
            ),
            (
                "Sustainability remains not_assessed across all 9 settlement-004 sites; "
                "fabricated part masses and workshop consumables remain null (not_assessed)."
            ),
            (
                "All counterfactual scenarios (baseline_r0, post_cap_inc_same_fleet, "
                "post_cap_inc_with_fleet_relief) and CAP-INC-01..06 remain strictly at "
                "readiness=R0, simulation_only=true, counterfactual_simulation_only=true, "
                "physical_operation_authorized=false, sterile_fluid_path=false, "
                "manufacturing_release=false, fabrication_release=false, "
                "eligible_for_fabrication=false, and human_review_required=true."
            ),
            (
                "deep-space-ship remains at physical_flight_ready=false and "
                "habitability_assessed=false (comparative_transit_ledger synthetic bookkeeping)."
            ),
            (
                "OCE fab handoff is strictly simulation-only R0 planning context and grants "
                "zero fabrication release or construction authority."
            ),
            (
                "Owner review and approval of synthetic settlement-004 CAP-INC simulation "
                "impact and OCE fab handoff pending (AI-assisted personal hobby and learning prototype)."
            ),
        ],
    }

    errors = validate_cap_inc_simulation_impact(document)
    if errors:
        raise TaskContractError(
            "built invalid settlement-004 CAP-INC simulation impact: " + "; ".join(errors)
        )
    # Smoke-check canonical JSON serialization via vendored settlement_004_contract.canonical_json
    _ = canonical_json(document)
    return document


__all__ = [
    "CAP_INC_IMPACT_SCHEMA",
    "COUNTERFACTUAL_CSV_COLUMNS",
    "COUNTERFACTUAL_SCENARIO_ORDER",
    "DEFAULT_CAP_INC_IMPACT_RELPATH",
    "DEFAULT_COUNTERFACTUAL_CSV_RELPATH",
    "DEFAULT_HUMANOID_GAPS_V4_CSV_RELPATH",
    "DEFAULT_SITE_SUMMARY_V4_CSV_RELPATH",
    "EXPECTED_SAME_FLEET_SATURATED_SITES",
    "EXPECTED_WITH_FLEET_RELIEF_SATURATED_SITES",
    "HUB_ALLOCATION_V4_COMMIT",
    "PINNED_COUNTERFACTUAL_CSV_BYTES",
    "PINNED_COUNTERFACTUAL_CSV_SHA256",
    "PINNED_HUMANOID_GAPS_V4_CSV_BYTES",
    "PINNED_HUMANOID_GAPS_V4_CSV_SHA256",
    "PINNED_SITE_SUMMARY_V4_CSV_BYTES",
    "PINNED_SITE_SUMMARY_V4_CSV_SHA256",
    "PORTFOLIO_S3_FLOOR_HOURS_PER_WEEK",
    "PORTFOLIO_UNIQUE_S2_CEILING_HOURS_PER_WEEK",
    "SETTLEMENT_004_OVERLAPPING_MULTI_SKILL_TASKS",
    "build_cap_inc_simulation_impact",
    "validate_cap_inc_simulation_impact",
]
