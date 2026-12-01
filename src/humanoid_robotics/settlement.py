"""Settlement-001 contribution emitter and per-zone robot_labor allocation view.

AI-assisted hobby and learning prototype. Derives daily robotics bay resource
entries directly from checked-in synthetic fixtures without imputing unmodeled
resources, and builds a deterministic per-zone ``robot_labor`` allocation view
across requesting settlement zones. BG-001..015 remain UNRESOLVED,
``sustainability`` remains ``not_assessed``, and no physical robot readiness,
fabrication release, or autonomous operation is claimed or authorized.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .custody import _scan_forbidden_flags
from .operating_cycles import CANONICAL_GATE_IDS, CYCLES_SCHEMA
from .robot_operations import (
    REQUIRED_FALSE_FLAGS,
    REQUIRED_TRUE_FLAGS,
    SCHEMA as REGISTRY_SCHEMA,
)
from .strict_json import load_strict
from .task import TaskContractError, _list, _object, _text

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

SCENARIO_SCHEMA = "settlement-scenario/1"
CONTRIBUTION_SCHEMA = "settlement-contribution/1"
ALLOCATION_SCHEMA = "humanoid-robotics/robot-labor-allocation/1"
REQUESTS_SCHEMA = "humanoid-robotics/robot-labor-requests/1"
SWEEP_REPORT_SCHEMA = "pocket-pal-inert-transfer-sweep/1"

REPO_NAME = "humanoid-robotics"
ZONE_ID = "robotics-bay"
EXPECTED_SCENARIO_ID = "settlement-001"
PINNED_SCENARIO_SHA256 = "7f0afd3e4553a3ba2560fba8256aba6ba68c4c8fb0c75b495e51cb2317f73e00"

DEFAULT_SCENARIO_RELPATH = "examples/settlement-001/scenario.json"
DEFAULT_REGISTRY_RELPATH = "examples/robot-operations-registry.json"
DEFAULT_OPERATING_CYCLES_RELPATH = "examples/operating-cycles-reviewed.json"
DEFAULT_SWEEP_REPORT_RELPATH = "examples/inert-transfer-sweep-report.json"
DEFAULT_REQUESTS_RELPATH = "examples/settlement-001/robot-labor-requests.json"

DEFAULT_GENERATED_BY = (
    "PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement "
    "--out examples/settlement-001/contribution.json"
)

DOMAIN_TO_ZONE = {
    "construction": "fabrication-yard",
    "farm": "farm",
    "habitat_maintenance": "life-support",
    "lab_bench_receipt": "bio-lab",
}
ZONE_TO_DOMAIN = {zone: domain for domain, zone in DOMAIN_TO_ZONE.items()}
CANONICAL_REQUESTING_ZONES = ("life-support", "farm", "fabrication-yard", "bio-lab")

QUANT_6 = Decimal("0.000001")
ZERO = Decimal("0")
SIXTY = Decimal("60")

ALLOCATION_NOTICE = (
    "Synthetic AI-assisted simulation-only per-zone robot_labor allocation view. "
    "Maps registry-derived daily robot hours across requesting settlement zones "
    "without claiming physical robot readiness, hardware validation, or autonomous "
    "operation. BG-001..015 remain UNRESOLVED and sustainability remains not_assessed."
)


def _dec(value: Any, field: str, *, allow_zero: bool = True) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TaskContractError(f"{field} must be numeric")
    if not math.isfinite(value):
        raise TaskContractError(f"{field} must be finite")
    if allow_zero:
        if value < 0:
            raise TaskContractError(f"{field} must be non-negative")
    else:
        if value <= 0:
            raise TaskContractError(f"{field} must be positive")
    return Decimal(str(value))


def _q6(value: Decimal) -> Decimal:
    return value.quantize(QUANT_6, rounding=ROUND_HALF_UP)


def _to_float(value: Decimal) -> float:
    quantized = _q6(value)
    if quantized == ZERO:
        return 0.0
    return float(quantized)


def _fmt_dec(value: Decimal) -> str:
    quantized = _q6(value).normalize()
    if quantized == ZERO:
        return "0"
    text = format(quantized, "f")
    return text


def canonical_json_bytes(document: Any) -> bytes:
    """Return canonical UTF-8 LF JSON bytes with sorted keys and 2-space indent."""
    text = (
        json.dumps(
            document,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    return text.encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_safe_output_path(path: Path, *, force: bool = False) -> Path:
    """Reject symlink targets, symlinked parent directories, directories, and unforced overwrites."""
    out_path = Path(path)
    if out_path.is_symlink():
        raise TaskContractError(f"refusing to write through symlinked --out path: {out_path}")
    for parent in out_path.parents:
        if parent.is_symlink():
            raise TaskContractError(f"refusing to write under symlink parent: {parent}")
    if out_path.is_dir():
        raise TaskContractError(f"--out path is a directory: {out_path}")
    if out_path.exists() and not force:
        raise TaskContractError(f"refusing to overwrite existing --out path: {out_path}")
    return out_path


def write_canonical_json(
    document: Any,
    out_path: Path,
    *,
    force: bool = False,
) -> tuple[bytes, str]:
    """Safely write canonical UTF-8 LF JSON bytes and return ``(payload, sha256)``."""
    target = check_safe_output_path(out_path, force=force)
    payload = canonical_json_bytes(document)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return payload, sha256_bytes(payload)


def _load_json_object(path: Path, field: str) -> tuple[dict[str, Any], str]:
    document, digest = load_strict(path, field, TaskContractError)
    return _object(document, field), digest


def _check_no_forbidden_flags(document: Any, field: str) -> None:
    hits = _scan_forbidden_flags(document)
    if hits:
        raise TaskContractError(f"{field} contains forbidden true flags: {', '.join(hits)}")


def _load_scenario(path: Path) -> tuple[dict[str, Any], str]:
    scenario, digest = _load_json_object(path, "settlement scenario")
    if scenario.get("schema") != SCENARIO_SCHEMA:
        raise TaskContractError(f"settlement scenario schema must be {SCENARIO_SCHEMA}")
    scenario_id = _text(scenario.get("scenario_id"), "scenario.scenario_id")
    if scenario.get("synthetic") is not True:
        raise TaskContractError("scenario.synthetic must be true")
    sites = _list(scenario.get("sites"), "scenario.sites")
    if not sites or not all(isinstance(s, str) and s.strip() for s in sites):
        raise TaskContractError("scenario.sites must be a non-empty list of strings")
    default_site = _text(scenario.get("default_site"), "scenario.default_site")
    if default_site not in sites:
        raise TaskContractError("scenario.default_site must be in scenario.sites")
    resources = _list(scenario.get("resources"), "scenario.resources")
    if (
        not resources
        or not all(isinstance(r, str) and r.strip() for r in resources)
        or len(set(resources)) != len(resources)
    ):
        raise TaskContractError("scenario.resources must be a non-empty list of unique strings")
    zones = _list(scenario.get("zones"), "scenario.zones")
    zone_map: dict[str, set[str]] = {}
    for index, raw_zone in enumerate(zones):
        zone = _object(raw_zone, f"scenario.zones[{index}]")
        zid = _text(zone.get("zone_id"), f"scenario.zones[{index}].zone_id")
        repos = _list(zone.get("repos"), f"scenario.zones[{index}].repos")
        if zid in zone_map:
            raise TaskContractError(f"duplicate scenario zone_id: {zid}")
        zone_map[zid] = {_text(r, f"scenario.zones[{index}].repos[]") for r in repos}
    if ZONE_ID not in zone_map or REPO_NAME not in zone_map[ZONE_ID]:
        raise TaskContractError(
            f"scenario.zones must declare repo {REPO_NAME!r} under zone {ZONE_ID!r}"
        )
    services = _list(scenario.get("services"), "scenario.services")
    service_ids = {
        _text(_object(raw_svc, f"scenario.services[{i}]").get("service_id"), f"scenario.services[{i}].service_id")
        for i, raw_svc in enumerate(services)
    }
    return {
        "raw": scenario,
        "scenario_id": scenario_id,
        "sites": list(sites),
        "default_site": default_site,
        "resources": list(resources),
        "zone_map": zone_map,
        "service_ids": service_ids,
    }, digest


def _extract_capacity(
    registry_path: Path,
    operating_cycles_path: Path,
    sweep_report_path: Path,
) -> dict[str, Any]:
    """Load and validate checked-in fixtures, deriving daily robot capacity and loads."""
    registry, registry_sha = _load_json_object(registry_path, "robot-operations registry")
    _check_no_forbidden_flags(registry, "robot-operations registry")
    if registry.get("schema") != REGISTRY_SCHEMA:
        raise TaskContractError(f"robot-operations registry schema must be {REGISTRY_SCHEMA}")
    if registry.get("scope") != "simulation_only":
        raise TaskContractError("robot-operations registry scope must be simulation_only")

    platforms_meta: dict[str, dict[str, Any]] = {}
    for index, raw_platform in enumerate(_list(registry.get("platforms"), "registry.platforms")):
        row = _object(raw_platform, f"registry.platforms[{index}]")
        pid = _text(row.get("platform_id"), f"registry.platforms[{index}].platform_id")
        pclass = _text(row.get("platform_class"), f"registry.platforms[{index}].platform_class")
        if pid in platforms_meta:
            raise TaskContractError(f"duplicate registry platform_id: {pid}")
        platforms_meta[pid] = {
            "platform_id": pid,
            "platform_class": pclass,
            "eligible_zones": set(),
            "operations_by_zone": {},
            "operation_count": 0,
        }

    for required_pid in ("pocket-pal", "bf-001"):
        if required_pid not in platforms_meta:
            raise TaskContractError(
                f"robot-operations registry must declare platform {required_pid!r}"
            )

    operations_list = _list(registry.get("operations"), "registry.operations")
    if not operations_list:
        raise TaskContractError("robot-operations registry operations must be non-empty")

    seen_ops: set[str] = set()
    zone_operations: dict[str, list[str]] = {zone: [] for zone in CANONICAL_REQUESTING_ZONES}
    pocket_pal_ops_by_zone: dict[str, int] = {zone: 0 for zone in CANONICAL_REQUESTING_ZONES}
    bf001_ops_by_zone: dict[str, int] = {zone: 0 for zone in CANONICAL_REQUESTING_ZONES}

    for index, raw_op in enumerate(operations_list):
        row = _object(raw_op, f"registry.operations[{index}]")
        op_id = _text(row.get("operation_id"), f"registry.operations[{index}].operation_id")
        if op_id in seen_ops:
            raise TaskContractError(f"duplicate registry operation_id: {op_id}")
        seen_ops.add(op_id)

        for flag in REQUIRED_TRUE_FLAGS:
            if row.get(flag) is not True:
                raise TaskContractError(
                    f"registry operation {op_id}: {flag} must remain true"
                )
        for flag in REQUIRED_FALSE_FLAGS:
            if row.get(flag) is not False:
                raise TaskContractError(
                    f"registry operation {op_id}: {flag} must remain false"
                )

        domain = _text(row.get("domain"), f"registry.operations[{index}].domain")
        if domain not in DOMAIN_TO_ZONE:
            raise TaskContractError(f"registry operation {op_id}: unrecognized domain {domain!r}")
        zone = DOMAIN_TO_ZONE[domain]

        pid = _text(row.get("platform_id"), f"registry.operations[{index}].platform_id")
        if pid not in platforms_meta:
            raise TaskContractError(f"registry operation {op_id}: unknown platform {pid!r}")

        pmeta = platforms_meta[pid]
        pmeta["eligible_zones"].add(zone)
        pmeta["operations_by_zone"].setdefault(zone, []).append(op_id)
        pmeta["operation_count"] += 1
        zone_operations[zone].append(op_id)
        if pid == "pocket-pal":
            pocket_pal_ops_by_zone[zone] += 1
        elif pid == "bf-001":
            bf001_ops_by_zone[zone] += 1

    # Load and validate Pocket Pal inert-transfer sweep report for nominal cycle duration & energy.
    sweep, sweep_sha = _load_json_object(sweep_report_path, "inert-transfer sweep report")
    _check_no_forbidden_flags(sweep, "inert-transfer sweep report")
    if sweep.get("schema") != SWEEP_REPORT_SCHEMA:
        raise TaskContractError(f"sweep report schema must be {SWEEP_REPORT_SCHEMA}")
    if sweep.get("concept_only") is not True or sweep.get("symbolic_model_only") is not True:
        raise TaskContractError("sweep report must remain concept_only and symbolic_model_only")
    if sweep.get("checked_poses") != 0:
        raise TaskContractError("sweep report checked_poses must remain 0")
    for flag in (
        "manufacturing_release",
        "physical_operation_authorized",
        "measured_capability",
        "physics_validated",
    ):
        if sweep.get(flag) is not False:
            raise TaskContractError(f"sweep report {flag} must remain false")

    pocket_pal_variant = None
    for index, raw_variant in enumerate(_list(sweep.get("variants"), "sweep.variants")):
        variant = _object(raw_variant, f"sweep.variants[{index}]")
        if (
            variant.get("variant_id") == "pocket_pal_humanoid"
            and variant.get("morphology") == "humanoid"
        ):
            pocket_pal_variant = variant
            break
    if pocket_pal_variant is None:
        raise TaskContractError("sweep report missing pocket_pal_humanoid variant")

    pocket_pal_cycle_minutes = _dec(
        pocket_pal_variant.get("baseline_duration_minutes"),
        "sweep.pocket_pal_humanoid.baseline_duration_minutes",
        allow_zero=False,
    )
    pocket_pal_cycle_hours = _q6(pocket_pal_cycle_minutes / SIXTY)
    pocket_pal_cycle_kwh = _dec(
        pocket_pal_variant.get("baseline_energy_kwh"),
        "sweep.pocket_pal_humanoid.baseline_energy_kwh",
        allow_zero=False,
    )

    # Load and validate BF-001 recurring operating cycles.
    cycles, cycles_sha = _load_json_object(operating_cycles_path, "operating-cycles document")
    _check_no_forbidden_flags(cycles, "operating-cycles document")
    if cycles.get("schema") != CYCLES_SCHEMA:
        raise TaskContractError(f"operating-cycles schema must be {CYCLES_SCHEMA}")
    if cycles.get("component_id") != "BF-001":
        raise TaskContractError("operating-cycles component_id must be BF-001")
    for flag in (
        "construction_authorized",
        "physical_operation_authorized",
        "physical_validation_performed",
        "one_time_construction_energy_included",
    ):
        if cycles.get(flag) is not False:
            raise TaskContractError(f"operating-cycles {flag} must remain false")

    cumulative = _object(
        cycles.get("cumulative_operating_energy"), "operating-cycles.cumulative_operating_energy"
    )
    for flag in (
        "one_time_construction_energy_included",
        "construction_energy_ledger_mutated",
        "measured_loader_performance",
    ):
        if cumulative.get(flag) is not False:
            raise TaskContractError(
                f"operating-cycles.cumulative_operating_energy.{flag} must remain false"
            )

    gate_rollup = _object(cycles.get("human_gate_rollup"), "operating-cycles.human_gate_rollup")
    if (
        gate_rollup.get("all_human_gates_unresolved") is not True
        or gate_rollup.get("human_gates_resolved") != 0
        or gate_rollup.get("unresolved_human_gate_ids") != list(CANONICAL_GATE_IDS)
    ):
        raise TaskContractError("operating-cycles must preserve all 15 BG-001..015 gates UNRESOLVED")

    days = cycles.get("days")
    if type(days) is not int or days <= 0:
        raise TaskContractError("operating-cycles.days must be a positive integer")
    daily_ledger = _list(cycles.get("daily_operating_ledger"), "operating-cycles.daily_operating_ledger")
    if len(daily_ledger) != days:
        raise TaskContractError("operating-cycles.daily_operating_ledger length must equal days")

    total_bf001_hours = ZERO
    total_bf001_delivered_kwh = ZERO
    total_bf001_charger_input_kwh = ZERO
    for index, raw_day in enumerate(daily_ledger):
        row = _object(raw_day, f"daily_operating_ledger[{index}]")
        total_bf001_hours += _dec(
            row.get("modeled_operating_hours"),
            f"daily_operating_ledger[{index}].modeled_operating_hours",
            allow_zero=False,
        )
        total_bf001_delivered_kwh += _dec(
            row.get("modeled_delivered_kwh"),
            f"daily_operating_ledger[{index}].modeled_delivered_kwh",
            allow_zero=False,
        )
        total_bf001_charger_input_kwh += _dec(
            row.get("modeled_charger_input_kwh"),
            f"daily_operating_ledger[{index}].modeled_charger_input_kwh",
            allow_zero=False,
        )

    days_dec = Decimal(days)
    bf001_hours_per_day = _q6(total_bf001_hours / days_dec)
    bf001_delivered_kwh_per_day = _q6(total_bf001_delivered_kwh / days_dec)
    bf001_charger_input_kwh_per_day = _q6(total_bf001_charger_input_kwh / days_dec)

    charging_window = _object(
        cycles.get("charging_window_assumptions"), "operating-cycles.charging_window_assumptions"
    )
    bf001_charging_efficiency = _dec(
        charging_window.get("charging_efficiency"),
        "charging_window_assumptions.charging_efficiency",
        allow_zero=False,
    )

    pocket_pal_op_count = platforms_meta["pocket-pal"]["operation_count"]
    bf001_op_count = platforms_meta["bf-001"]["operation_count"]
    if pocket_pal_op_count <= 0:
        raise TaskContractError("robot-operations registry must include at least one pocket-pal operation")
    if bf001_op_count <= 0:
        raise TaskContractError("robot-operations registry must include at least one bf-001 operation")

    pocket_pal_hours_per_day = _q6(Decimal(pocket_pal_op_count) * pocket_pal_cycle_hours)
    pocket_pal_electricity_kwh_per_day = _q6(Decimal(pocket_pal_op_count) * pocket_pal_cycle_kwh)

    total_robot_hours_per_day = _q6(pocket_pal_hours_per_day + bf001_hours_per_day)
    total_electricity_kwh_per_day = _q6(
        pocket_pal_electricity_kwh_per_day + bf001_charger_input_kwh_per_day
    )
    # Every registered operation has human_review_required=true and physical_operation_authorized=false,
    # and all 15 BG-* gates remain UNRESOLVED: 1:1 human supervision per modeled robot operating hour.
    total_crew_hours_per_day = total_robot_hours_per_day

    # Compute per-zone baseline hours directly from registered operations + BF-001 daily ledger.
    bf001_zones = sorted(platforms_meta["bf-001"]["eligible_zones"])
    bf001_zone_hours: dict[str, Decimal] = {zone: ZERO for zone in CANONICAL_REQUESTING_ZONES}
    if len(bf001_zones) == 1:
        bf001_zone_hours[bf001_zones[0]] = bf001_hours_per_day
    else:
        allocated_bf001 = ZERO
        for idx, zone in enumerate(bf001_zones):
            if idx == len(bf001_zones) - 1:
                bf001_zone_hours[zone] = _q6(bf001_hours_per_day - allocated_bf001)
            else:
                share = _q6(
                    bf001_hours_per_day * Decimal(bf001_ops_by_zone[zone]) / Decimal(bf001_op_count)
                )
                bf001_zone_hours[zone] = share
                allocated_bf001 += share

    baseline_hours_by_zone: dict[str, Decimal] = {}
    for zone in CANONICAL_REQUESTING_ZONES:
        pp_hours = _q6(Decimal(pocket_pal_ops_by_zone[zone]) * pocket_pal_cycle_hours)
        baseline_hours_by_zone[zone] = _q6(pp_hours + bf001_zone_hours[zone])

    platform_pools = {
        "pocket-pal": {
            "platform_id": "pocket-pal",
            "platform_class": platforms_meta["pocket-pal"]["platform_class"],
            "available_hours_per_day": pocket_pal_hours_per_day,
            "electricity_kwh_per_day": pocket_pal_electricity_kwh_per_day,
            "eligible_zones": sorted(platforms_meta["pocket-pal"]["eligible_zones"]),
            "operation_count": pocket_pal_op_count,
        },
        "bf-001": {
            "platform_id": "bf-001",
            "platform_class": platforms_meta["bf-001"]["platform_class"],
            "available_hours_per_day": bf001_hours_per_day,
            "electricity_kwh_per_day": bf001_charger_input_kwh_per_day,
            "eligible_zones": bf001_zones,
            "operation_count": bf001_op_count,
        },
    }

    return {
        "digests": {
            "registry_sha256": registry_sha,
            "operating_cycles_sha256": cycles_sha,
            "sweep_report_sha256": sweep_sha,
        },
        "operation_count": len(seen_ops),
        "pocket_pal": {
            "operation_count": pocket_pal_op_count,
            "ops_by_zone": pocket_pal_ops_by_zone,
            "cycle_minutes": pocket_pal_cycle_minutes,
            "cycle_hours": pocket_pal_cycle_hours,
            "cycle_kwh": pocket_pal_cycle_kwh,
            "hours_per_day": pocket_pal_hours_per_day,
            "electricity_kwh_per_day": pocket_pal_electricity_kwh_per_day,
        },
        "bf001": {
            "operation_count": bf001_op_count,
            "ops_by_zone": bf001_ops_by_zone,
            "days": days,
            "hours_per_day": bf001_hours_per_day,
            "delivered_kwh_per_day": bf001_delivered_kwh_per_day,
            "charger_input_kwh_per_day": bf001_charger_input_kwh_per_day,
            "charging_efficiency": bf001_charging_efficiency,
        },
        "totals": {
            "robot_hours_per_day": total_robot_hours_per_day,
            "electricity_kwh_per_day": total_electricity_kwh_per_day,
            "crew_hours_per_day": total_crew_hours_per_day,
        },
        "zone_operations": zone_operations,
        "baseline_hours_by_zone": baseline_hours_by_zone,
        "platform_pools": platform_pools,
    }


def _resolve_input_paths(
    repo_root: Path,
    scenario_path: Path | None,
    registry_path: Path | None,
    operating_cycles_path: Path | None,
    sweep_report_path: Path | None,
) -> tuple[Path, Path, Path, Path]:
    root = Path(repo_root).resolve()
    return (
        Path(scenario_path) if scenario_path is not None else root / DEFAULT_SCENARIO_RELPATH,
        Path(registry_path) if registry_path is not None else root / DEFAULT_REGISTRY_RELPATH,
        (
            Path(operating_cycles_path)
            if operating_cycles_path is not None
            else root / DEFAULT_OPERATING_CYCLES_RELPATH
        ),
        (
            Path(sweep_report_path)
            if sweep_report_path is not None
            else root / DEFAULT_SWEEP_REPORT_RELPATH
        ),
    )


def build_settlement_contribution(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    operating_cycles_path: Path | None = None,
    sweep_report_path: Path | None = None,
    site: str | None = None,
    generated_by: str = DEFAULT_GENERATED_BY,
) -> dict[str, Any]:
    """Derive ``humanoid-robotics`` settlement-contribution/1 JSON from checked-in fixtures."""
    scen_p, reg_p, cyc_p, swp_p = _resolve_input_paths(
        repo_root, scenario_path, registry_path, operating_cycles_path, sweep_report_path
    )
    scenario, scenario_sha = _load_scenario(scen_p)
    target_site = scenario["default_site"] if site is None else _text(site, "site")
    if target_site not in scenario["sites"]:
        raise TaskContractError(
            f"site {target_site!r} is not in scenario.sites {scenario['sites']}"
        )

    cap = _extract_capacity(reg_p, cyc_p, swp_p)
    pp = cap["pocket_pal"]
    bf = cap["bf001"]
    totals = cap["totals"]
    bzone = cap["baseline_hours_by_zone"]

    derived_source_ref = (
        f"{DEFAULT_REGISTRY_RELPATH}, {DEFAULT_OPERATING_CYCLES_RELPATH}, "
        f"{DEFAULT_SWEEP_REPORT_RELPATH}"
    )

    resource_entries_by_name = {
        "electricity_kwh_per_day": {
            "resource": "electricity_kwh_per_day",
            "direction": "demand",
            "value": _to_float(totals["electricity_kwh_per_day"]),
            "status": "derived",
            "basis": (
                f"Daily recurring modeled robot electrical demand: {pp['operation_count']} registered "
                f"Pocket Pal operations * {_fmt_dec(pp['cycle_kwh'])} kWh/cycle "
                f"({_fmt_dec(pp['electricity_kwh_per_day'])} kWh/day; no unmodeled Pocket Pal charger "
                f"loss imputed) plus BF-001 recurring daily charger input "
                f"{_fmt_dec(bf['charger_input_kwh_per_day'])} kWh/day "
                f"({_fmt_dec(bf['delivered_kwh_per_day'])} kWh/day delivered at "
                f"{_fmt_dec(bf['charging_efficiency'])} efficiency over {bf['days']} days; "
                f"one-time construction energy excluded) = "
                f"{_fmt_dec(totals['electricity_kwh_per_day'])} kWh/day."
            ),
            "source_ref": derived_source_ref,
        },
        "water_l_per_day": {
            "resource": "water_l_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "humanoid-robotics models electromechanical robot concepts and inert logistics custody "
                "only and does not model robotics bay process or cooling water; water budgets remain "
                "owned by habitat-resource-sandbox and rural-florida-agriculture (not imputed)."
            ),
            "source_ref": "docs/architecture.md",
        },
        "floor_area_m2": {
            "resource": "floor_area_m2",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "robots/pocket-pal/profile.json and examples/inert-transfer-variants.json record "
                "symbolic workspace classes (mobile_biped_corridor_and_bench) without measured "
                "robotics bay floor area m2; not imputed."
            ),
            "source_ref": "robots/pocket-pal/profile.json",
        },
        "crew_hours_per_day": {
            "resource": "crew_hours_per_day",
            "direction": "demand",
            "value": _to_float(totals["crew_hours_per_day"]),
            "status": "derived",
            "basis": (
                f"Daily human supervision/review hours under the mandatory 1:1 oversight boundary: "
                f"all {cap['operation_count']}/{cap['operation_count']} operations in "
                f"examples/robot-operations-registry.json keep human_review_required=true and "
                f"physical_operation_authorized=false, and examples/operating-cycles-reviewed.json "
                f"keeps BG-001..015 UNRESOLVED (zero unsupervised autonomy). Derived as 1.0 crew "
                f"supervision hour per modeled robot hour = {_fmt_dec(pp['hours_per_day'])} h/day "
                f"(Pocket Pal) + {_fmt_dec(bf['hours_per_day'])} h/day (BF-001) = "
                f"{_fmt_dec(totals['crew_hours_per_day'])} h/day; unmodeled hardware repair hours "
                f"are not separately imputed."
            ),
            "source_ref": derived_source_ref,
        },
        "robot_hours_per_day": {
            "resource": "robot_hours_per_day",
            "direction": "supply",
            "value": _to_float(totals["robot_hours_per_day"]),
            "status": "derived",
            "basis": (
                f"Daily simulation-only robot operating hours supplied across requesting zones: "
                f"{pp['operation_count']} registered Pocket Pal operations * "
                f"{_fmt_dec(pp['cycle_minutes'])} min/60 ({_fmt_dec(pp['cycle_hours'])} h/cycle) = "
                f"{_fmt_dec(pp['hours_per_day'])} h/day (fabrication-yard "
                f"{_fmt_dec(bzone['fabrication-yard'])} h, farm {_fmt_dec(Decimal(pp['ops_by_zone']['farm']) * pp['cycle_hours'])} h, "
                f"life-support {_fmt_dec(bzone['life-support'])} h, bio-lab {_fmt_dec(bzone['bio-lab'])} h) "
                f"plus BF-001 recurring outdoor operating ledger {_fmt_dec(bf['hours_per_day'])} h/day "
                f"(farm) = {_fmt_dec(totals['robot_hours_per_day'])} h/day; simulation-only, no "
                f"physical operation authorized."
            ),
            "source_ref": derived_source_ref,
        },
        "drone_flight_minutes_per_day": {
            "resource": "drone_flight_minutes_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "examples/fleet-coverage-check.json audits read-only aggregate synthetic survey "
                "receipts from follow-me-drone-agent and does not schedule or consume daily drone "
                "flight minutes; aerial scheduling remains owned by drone-ops (not imputed)."
            ),
            "source_ref": "examples/fleet-coverage-check.json",
        },
        "oxygen_kg_per_day": {
            "resource": "oxygen_kg_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "humanoid-robotics models electromechanical robot concepts only and does not model "
                "crew metabolic or bay oxygen consumption; atmosphere ledgers remain owned by "
                "habitat-resource-sandbox (not imputed)."
            ),
            "source_ref": "docs/architecture.md",
        },
        "consumables_kg_per_day": {
            "resource": "consumables_kg_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "examples/pocket-pal-readiness-check.json records hardware_reference and robot "
                "spare masses as unmeasured with manufacturing_release=false; daily spare and "
                "consumable mass is not imputed."
            ),
            "source_ref": "examples/pocket-pal-readiness-check.json",
        },
        "food_kcal_per_day": {
            "resource": "food_kcal_per_day",
            "direction": "demand",
            "value": None,
            "status": "not_assessed",
            "basis": (
                "humanoid-robotics models robot concepts and inert custody logistics only and does "
                "not model resident caloric food demand; not imputed."
            ),
            "source_ref": "docs/architecture.md",
        },
    }

    # Emit in exact canonical scenario.resources order, verifying full coverage.
    resources = []
    for res_name in scenario["resources"]:
        if res_name not in resource_entries_by_name:
            raise TaskContractError(f"unhandled canonical scenario resource: {res_name}")
        resources.append(resource_entries_by_name[res_name])

    services = [
        {
            "service_id": "robot_labor",
            "direction": "provides",
            "counterpart_zone": None,
            "status": "derived",
            "description": (
                f"Supervised simulation-only robot labor capacity "
                f"({_fmt_dec(totals['robot_hours_per_day'])} h/day: "
                f"{_fmt_dec(pp['hours_per_day'])} h/day Pocket Pal humanoid concept + "
                f"{_fmt_dec(bf['hours_per_day'])} h/day BF-001 recurring outdoor cycles) "
                f"mapped across requesting settlement zones (farm, fabrication-yard, bio-lab, "
                f"life-support) via the per-zone robot_labor allocation view; no physical "
                f"operation or hardware readiness claimed."
            ),
        },
        {
            "service_id": "power_and_water_utilities",
            "direction": "needs",
            "counterpart_zone": "life-support",
            "status": "derived",
            "description": (
                f"Needs shared electrical bus charging supply "
                f"({_fmt_dec(totals['electricity_kwh_per_day'])} kWh/day modeled recurring demand: "
                f"{_fmt_dec(pp['electricity_kwh_per_day'])} kWh/day Pocket Pal + "
                f"{_fmt_dec(bf['charger_input_kwh_per_day'])} kWh/day BF-001 charger input) "
                f"coordinated with habitat shared-bus reserve-margin replays; robotics bay water "
                f"demand remains not_assessed."
            ),
        },
        {
            "service_id": "fabrication_bay_time",
            "direction": "needs",
            "counterpart_zone": "fabrication-yard",
            "status": "planned",
            "description": (
                "Needs shared workshop machining, welding, and part fabrication bay capacity for "
                "future humanoid robot structural spares, brackets, and inert fixture hardware "
                "(Stage 3 fabrication remains blocked; manufacturing_release is false)."
            ),
        },
        {
            "service_id": "equipment_maintenance",
            "direction": "needs",
            "counterpart_zone": "fabrication-yard",
            "status": "planned",
            "description": (
                "Needs mechanical, electrical, actuator, and powertrain inspection and repair "
                "support for Pocket Pal and BF-001 concept platforms once subsystem bench "
                "qualification exists."
            ),
        },
        {
            "service_id": "crew_training",
            "direction": "needs",
            "counterpart_zone": "training-center",
            "status": "derived",
            "description": (
                "Needs operator supervision training and shared-workspace scheduling exercises "
                "grounded in examples/course-scheduling-fixture.json and the uniStem "
                "humanoid-workspace lab schedule (link-only boundary preserved)."
            ),
        },
    ]

    dependencies = [
        {
            "on_repo": "habitat-resource-sandbox",
            "reason": "Shared electrical bus power supply, reserve-margin profiles, and habitat maintenance concept linkage.",
        },
        {
            "on_repo": "open-construction-equipment",
            "reason": "BUNKER-01 robot interface register (RI-015/019/020), work breakdown (BW-015/019/020), BG-001..015 gates, BF-001 recurring operating cycles, and fabrication/maintenance bay support.",
        },
        {
            "on_repo": "rural-florida-agriculture",
            "reason": "Farm dry-yard task schedule (yard-schedule-example.json) and midday solar surplus charging windows for Pocket Pal and BF-001 rehearsals.",
        },
        {
            "on_repo": "uniStemCourseSimulators",
            "reason": "Shared-workspace operator training exercises and formative scheduling lab (humanoid-workspace.csv; link-only boundary preserved).",
        },
        {
            "on_repo": "bioprinting-workbench",
            "reason": "Inert lab-bench custody receipt and hash-linked custody-chain schemas accepted by audit-custody.",
        },
        {
            "on_repo": "organoid-phenotyping",
            "reason": "Development-only inert size-interval handoff receipt schema accepted by audit-custody.",
        },
        {
            "on_repo": "machine-cad-agent",
            "reason": "Pocket Pal CAD geometry, unmeasured hardware reference, and inert-transfer variant/sweep fixtures (CAD ownership stays upstream).",
        },
    ]

    gates = [
        "BG-001..015 remain UNRESOLVED (human authority required; construction_authorized=false, physical_operation_authorized=false).",
        "Sustainability remains not_assessed across all modeled sites and robotics bay operations.",
        "Pocket Pal remains at digital_concept stage with checked_poses == 0, manufacturing_release=false, eligible_for_fabrication=false, and all Stage 1-4 readiness gates blocked.",
        "All 14 operations in examples/robot-operations-registry.json keep simulation_only=true, physical_operation_authorized=false, and human_review_required=true; no autonomous or physical robot operation is claimed or authorized.",
        "Owner review and approval of synthetic settlement-001 contribution and per-zone robot_labor allocation view pending (agent-run hobby/learning prototype).",
    ]

    return {
        "schema": CONTRIBUTION_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "site": target_site,
        "synthetic": True,
        "resources": resources,
        "services": services,
        "dependencies": dependencies,
        "gates": gates,
        "generated_by": _text(generated_by, "generated_by"),
    }


def _load_requests_fixture(
    requests_path: Path,
    scenario: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    document, digest = _load_json_object(requests_path, "robot-labor requests fixture")
    _check_no_forbidden_flags(document, "robot-labor requests fixture")
    if document.get("schema") != REQUESTS_SCHEMA:
        raise TaskContractError(f"robot-labor requests schema must be {REQUESTS_SCHEMA}")
    if document.get("scenario_id") != scenario["scenario_id"]:
        raise TaskContractError(
            f"robot-labor requests scenario_id must match {scenario['scenario_id']!r}"
        )
    if document.get("synthetic") is not True:
        raise TaskContractError("robot-labor requests synthetic must be true")
    if document.get("scope") != "simulation_only":
        raise TaskContractError("robot-labor requests scope must be simulation_only")
    requests = _list(document.get("requests"), "robot-labor requests.requests")
    if not requests:
        raise TaskContractError("robot-labor requests.requests must be non-empty")
    return requests, digest


def _validate_zone_requests(
    raw_requests: list[Any],
    valid_zones: set[str],
) -> list[dict[str, Any]]:
    if not isinstance(raw_requests, list) or not raw_requests:
        raise TaskContractError("zone_requests must be a non-empty list")
    parsed: list[dict[str, Any]] = []
    seen_zones: set[str] = set()
    for index, raw_row in enumerate(raw_requests):
        row = _object(raw_row, f"requests[{index}]")
        zone_id = _text(row.get("zone_id"), f"requests[{index}].zone_id")
        if zone_id not in valid_zones:
            raise TaskContractError(
                f"requests[{index}].zone_id {zone_id!r} is not declared in scenario.zones"
            )
        if zone_id in seen_zones:
            raise TaskContractError(f"duplicate requesting zone_id: {zone_id}")
        seen_zones.add(zone_id)

        priority = row.get("priority")
        if isinstance(priority, bool) or not isinstance(priority, int) or priority <= 0:
            raise TaskContractError(f"requests[{index}].priority must be a positive integer")

        requested = _q6(
            _dec(
                row.get("requested_hours_per_day"),
                f"requests[{index}].requested_hours_per_day",
                allow_zero=True,
            )
        )
        rationale = _text(row.get("rationale"), f"requests[{index}].rationale")
        parsed.append(
            {
                "zone_id": zone_id,
                "priority": priority,
                "requested_hours_per_day": requested,
                "rationale": rationale,
            }
        )
    return parsed


def allocate_robot_labor(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    scenario_path: Path | None = None,
    registry_path: Path | None = None,
    operating_cycles_path: Path | None = None,
    sweep_report_path: Path | None = None,
    requests_path: Path | None = None,
    zone_requests: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically allocate available robot_hours_per_day across requesting settlement zones.

    Platforms are matched strictly to settlement zones where they hold registered
    operations in ``robot-operations-registry.json``. Within each priority step
    (ordered by ``(priority, zone_id)``), zone-specialized platforms (fewer eligible
    zones, e.g. ``bf-001`` for ``farm``) are dispatched before multi-zone platforms
    (``pocket-pal``), preserving general-purpose capacity for zones without a
    specialized platform.
    """
    if requests_path is not None and zone_requests is not None:
        raise TaskContractError("pass at most one of requests_path or zone_requests")

    scen_p, reg_p, cyc_p, swp_p = _resolve_input_paths(
        repo_root, scenario_path, registry_path, operating_cycles_path, sweep_report_path
    )
    scenario, scenario_sha = _load_scenario(scen_p)
    cap = _extract_capacity(reg_p, cyc_p, swp_p)
    bzone = cap["baseline_hours_by_zone"]
    platform_pools = cap["platform_pools"]

    requests_sha: str | None = None
    if requests_path is not None:
        raw_reqs, requests_sha = _load_requests_fixture(Path(requests_path), scenario)
        request_source = "requests_fixture"
    elif zone_requests is not None:
        raw_reqs = zone_requests
        request_source = "inline_requests"
    else:
        raw_reqs = [
            {
                "zone_id": zone,
                "priority": idx,
                "requested_hours_per_day": _to_float(bzone[zone]),
                "rationale": (
                    f"Registry-derived baseline daily hours for domain {ZONE_TO_DOMAIN[zone]!r} "
                    f"({len(cap['zone_operations'][zone])} registered operations)."
                ),
            }
            for idx, zone in enumerate(CANONICAL_REQUESTING_ZONES, 1)
        ]
        request_source = "registry_baseline"

    validated_requests = _validate_zone_requests(raw_reqs, set(scenario["zone_map"].keys()))
    ordered_requests = sorted(validated_requests, key=lambda r: (r["priority"], r["zone_id"]))

    remaining: dict[str, Decimal] = {
        pid: pool["available_hours_per_day"] for pid, pool in platform_pools.items()
    }
    allocated_by_platform_total: dict[str, Decimal] = {pid: ZERO for pid in platform_pools}

    zone_rows: list[dict[str, Any]] = []
    total_requested = ZERO
    total_allocated = ZERO
    total_deficit = ZERO

    for req in ordered_requests:
        zone_id = req["zone_id"]
        requested = req["requested_hours_per_day"]
        total_requested += requested

        eligible_pids = sorted(
            (
                pid
                for pid, pool in platform_pools.items()
                if zone_id in pool["eligible_zones"]
            ),
            key=lambda pid: (len(platform_pools[pid]["eligible_zones"]), pid),
        )

        need_left = requested
        alloc_by_platform: dict[str, float] = {pid: 0.0 for pid in eligible_pids}
        zone_allocated = ZERO

        for pid in eligible_pids:
            if need_left <= ZERO:
                break
            avail = remaining[pid]
            if avail <= ZERO:
                continue
            take = avail if avail <= need_left else need_left
            take = _q6(take)
            remaining[pid] = _q6(remaining[pid] - take)
            allocated_by_platform_total[pid] = _q6(allocated_by_platform_total[pid] + take)
            alloc_by_platform[pid] = _to_float(take)
            zone_allocated = _q6(zone_allocated + take)
            need_left = _q6(need_left - take)

        deficit = _q6(requested - zone_allocated)
        total_allocated = _q6(total_allocated + zone_allocated)
        total_deficit = _q6(total_deficit + deficit)

        if requested == ZERO:
            fulfillment = 1.0
            status = "zero_request"
        elif deficit == ZERO:
            fulfillment = 1.0
            status = "fulfilled"
        elif zone_allocated > ZERO:
            fulfillment = _to_float(zone_allocated / requested)
            status = "partial_deficit"
        else:
            fulfillment = 0.0
            status = "unmet_deficit"

        zone_ops = cap["zone_operations"].get(zone_id, [])
        zone_rows.append(
            {
                "zone_id": zone_id,
                "priority": req["priority"],
                "registry_domain": ZONE_TO_DOMAIN.get(zone_id),
                "registered_operation_count": len(zone_ops),
                "registered_operation_ids": list(zone_ops),
                "eligible_platforms": eligible_pids,
                "baseline_registered_hours_per_day": _to_float(bzone.get(zone_id, ZERO)),
                "requested_hours_per_day": _to_float(requested),
                "allocated_hours_per_day": _to_float(zone_allocated),
                "allocated_by_platform": alloc_by_platform,
                "deficit_hours_per_day": _to_float(deficit),
                "fulfillment_fraction": fulfillment,
                "status": status,
                "rationale": req["rationale"],
            }
        )

    total_available = cap["totals"]["robot_hours_per_day"]
    total_unallocated = _q6(total_available - total_allocated)

    if total_deficit == ZERO and total_unallocated == ZERO:
        overall_status = "balanced"
    elif total_deficit == ZERO and total_unallocated > ZERO:
        overall_status = "surplus"
    elif total_deficit > ZERO and total_unallocated == ZERO:
        overall_status = "deficit"
    else:
        overall_status = "constrained_deficit"

    by_platform = {}
    for pid in sorted(platform_pools):
        pool = platform_pools[pid]
        by_platform[pid] = {
            "platform_class": pool["platform_class"],
            "operation_count": pool["operation_count"],
            "eligible_zones": list(pool["eligible_zones"]),
            "available_hours_per_day": _to_float(pool["available_hours_per_day"]),
            "allocated_hours_per_day": _to_float(allocated_by_platform_total[pid]),
            "unallocated_hours_per_day": _to_float(remaining[pid]),
        }

    return {
        "schema": ALLOCATION_SCHEMA,
        "scenario_id": scenario["scenario_id"],
        "scenario_sha256": scenario_sha,
        "repo": REPO_NAME,
        "zone_id": ZONE_ID,
        "service_id": "robot_labor",
        "request_source": request_source,
        "allocation_policy": (
            "priority_then_zone_id; zone_specialized_platforms_before_general_platforms; "
            "strict_registry_domain_eligibility"
        ),
        "overall_status": overall_status,
        "summary": {
            "total_available_hours_per_day": _to_float(total_available),
            "total_requested_hours_per_day": _to_float(total_requested),
            "total_allocated_hours_per_day": _to_float(total_allocated),
            "total_unallocated_hours_per_day": _to_float(total_unallocated),
            "total_deficit_hours_per_day": _to_float(total_deficit),
            "requesting_zone_count": len(zone_rows),
            "fulfilled_zone_count": sum(1 for row in zone_rows if row["status"] == "fulfilled"),
            "deficit_zone_count": sum(
                1 for row in zone_rows if row["status"] in ("partial_deficit", "unmet_deficit")
            ),
        },
        "by_platform": by_platform,
        "zones": zone_rows,
        "source_digests": {
            "scenario_sha256": scenario_sha,
            "registry_sha256": cap["digests"]["registry_sha256"],
            "operating_cycles_sha256": cap["digests"]["operating_cycles_sha256"],
            "sweep_report_sha256": cap["digests"]["sweep_report_sha256"],
            "requests_sha256": requests_sha,
        },
        "boundaries": {
            "synthetic": True,
            "scope": "simulation_only",
            "physical_operation_authorized": False,
            "manufacturing_release": False,
            "hardware_readiness_claimed": False,
            "human_review_required": True,
            "gates_unresolved": True,
            "unresolved_gate_ids": list(CANONICAL_GATE_IDS),
            "sustainability": "not_assessed",
        },
        "notice": ALLOCATION_NOTICE,
    }
