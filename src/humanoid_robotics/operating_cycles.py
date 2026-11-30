"""Independently audit a reviewed OCE-CTL-01 operating-cycles export as bounded bookkeeping.

The audit re-derives the multi-day recurring operating ledger arithmetic from the
supplied ``open-construction-equipment/operating-cycles/1`` bytes, compares the
recorded component-manifest pin against supplied component-manifest.json bytes,
keeps one-time construction energy out of the recurring operating ledger, requires
all 15 BG-* human gates to remain UNRESOLVED, and resolves any optional
``workPackageId`` cross-reference against a supplied work-breakdown register.
Deferred or blocked outcomes never fabricate a verdict, and no pass outcome
establishes equipment capability, measured energy, task completion, site
readiness or authorization of any physical work.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

from .custody import _scan_forbidden_flags
from .task import SHA256_RE, TaskContractError, _number

AUDIT_SCHEMA = "humanoid-robotics/operating-cycles-audit/1"
CYCLES_SCHEMA = "open-construction-equipment/operating-cycles/1"
PIN_EXPORT_ID = "BUNKER-01-COMPONENT-MANIFEST"
PLATFORM_ID = "OCE-CTL-01"
COMPONENT_ID = "BF-001"
PROJECT_ID = "BUNKER-01"
LEDGER_SCOPE = "RECURRING_OUTDOOR_OPERATING_ONLY"
CANONICAL_GATE_IDS = tuple(f"BG-{index:03d}" for index in range(1, 16))
CYCLE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
BW_ID_RE = re.compile(r"^BW-[0-9]{3}$")
ALLOWED_DOMAINS = ("dry_yard", "agriculture_support", "utility_corridor")
ALLOWED_CADENCE_UNITS = ("day", "week")
CONSTRUCTION_FLAG_KEYS = (
    "one_time_construction_energy_included",
    "construction_energy_ledger_mutated",
    "construction_authorized",
)
CONSTRUCTION_ENERGY_KEY_RE = re.compile(r"construction.*energy|energy.*construction", re.IGNORECASE)
LINKAGE_KEYS = ("workPackageId", "work_package_id")
TOL = 1e-6
AGGREGATE_TOL = 1e-4
NOTICE = (
    "Bounded bookkeeping audit of synthetic operating-cycle bytes only; establishes no "
    "capability, safety, task completion or readiness and authorizes no physical work."
)
LIMITATIONS = (
    "Bookkeeping and supplied-byte consistency only; no authenticity, independent "
    "OCE-CTL-01 duty-cycle replay, equipment capability, measured energy, task "
    "completion or site readiness is established."
)


class _Rejected(ValueError):
    """Internal: a document check failed, so the audit reports blocked."""


def _pairs(items):
    out = {}
    for key, value in items:
        if key in out:
            raise TaskContractError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_constant(name):
    raise TaskContractError(f"invalid JSON constant: {name}")


def _read_document(path, field):
    try:
        raw = Path(path).read_bytes()
    except OSError as error:
        raise TaskContractError(f"cannot read {field}: {error}") from error
    try:
        document = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TaskContractError(f"{field} is not valid JSON: {error}") from error
    return document, hashlib.sha256(raw).hexdigest()


def _require(condition, message):
    if not condition:
        raise _Rejected(message)


def _require_object(value, field):
    if not isinstance(value, dict):
        raise _Rejected(f"{field}: expected object")
    return value


def _require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise _Rejected(f"{field}: expected non-empty string")
    return value


def _positive(value, field):
    number = _number(value, field)
    _require(number > 0, f"{field} must be positive")
    return number


def _close(left, right, tol=TOL):
    return math.isclose(left, right, rel_tol=0, abs_tol=tol)


def _walk(node, path="$"):
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{path}.{key}"
            yield child, key, value
            yield from _walk(value, child)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _walk(item, f"{path}[{index}]")


def _register_package_ids(raw):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise TaskContractError(f"work-breakdown register is not valid UTF-8: {error}") from error
    try:
        rows = list(csv.reader(io.StringIO(text), strict=True))
    except csv.Error as error:
        raise TaskContractError(f"work-breakdown register is not valid CSV: {error}") from error
    if not rows:
        raise TaskContractError("work-breakdown register is empty")
    header = rows[0]
    if "id" not in header:
        raise TaskContractError("work-breakdown register has no id column")
    column = header.index("id")
    ids = []
    for row in rows[1:]:
        if len(row) <= column:
            continue
        package_id = row[column].strip()
        if package_id:
            ids.append(package_id)
    return ids


def _audit(document, manifest_hash, register_ids, register_supplied):
    _require(isinstance(document, dict), "document must be a JSON object")
    _require(document.get("schema") == CYCLES_SCHEMA, "document schema")
    _require(document.get("schema_version") == "1.0.0", "schema_version must be 1.0.0")
    _require(document.get("status") == "SYNTHETIC_UNREVIEWED", "status must be SYNTHETIC_UNREVIEWED")
    _require(document.get("unit_system") == "SI", "unit_system must be SI")
    _require(document.get("platform_id") == PLATFORM_ID, f"platform_id must be {PLATFORM_ID}")
    _require(document.get("component_id") == COMPONENT_ID, f"component_id must be {COMPONENT_ID}")
    _require(document.get("project_id") == PROJECT_ID, f"project_id must be {PROJECT_ID}")
    _require_text(document.get("export_id"), "export_id")
    for key in ("construction_authorized", "physical_operation_authorized",
                "physical_validation_performed", "one_time_construction_energy_included"):
        _require(document.get(key) is False, f"{key} must be false")

    privacy = _require_object(document.get("privacy_boundary"), "privacy_boundary")
    _require(privacy.get("site_known") is False, "privacy_boundary.site_known must be false")
    _require(privacy.get("site_identity_retained") is False,
             "privacy_boundary.site_identity_retained must be false")
    _require(privacy.get("fail_closed_privacy_enforced") is True,
             "privacy_boundary.fail_closed_privacy_enforced must be true")
    _require_text(privacy.get("anonymous_site_label"), "privacy_boundary.anonymous_site_label")

    boundaries = _require_object(document.get("authorization_boundaries"), "authorization_boundaries")
    for key in ("construction_authorized", "physical_operation_authorized",
                "physical_validation_performed", "one_time_construction_energy_included"):
        _require(boundaries.get(key) is False, f"authorization_boundaries.{key} must be false")

    for hit in _scan_forbidden_flags(document):
        raise _Rejected(f"forbidden flag {hit}")
    for path, key, value in _walk(document):
        if key in CONSTRUCTION_FLAG_KEYS and value is True:
            raise _Rejected(f"construction flag true at {path}")
        if (CONSTRUCTION_ENERGY_KEY_RE.search(key) and isinstance(value, (int, float))
                and not isinstance(value, bool) and value > 0):
            raise _Rejected(f"construction energy value at {path}")

    days = document.get("days")
    _require(type(days) is int and 1 <= days <= 30, "days must be an integer between 1 and 30")

    pin = _require_object(document.get("component_manifest_pin"), "component_manifest_pin")
    _require(pin.get("export_id") == PIN_EXPORT_ID, "component_manifest_pin.export_id")
    expected_pin = pin.get("sha256")
    _require(isinstance(expected_pin, str) and SHA256_RE.fullmatch(expected_pin),
             "component_manifest_pin.sha256 must be a lowercase SHA-256")
    _require_text(pin.get("source"), "component_manifest_pin.source")
    _require(expected_pin == manifest_hash,
             "component_manifest_pin digest does not match the supplied manifest bytes")

    window = _require_object(document.get("charging_window_assumptions"), "charging_window_assumptions")
    _require(window.get("data_classification") == "synthetic_assumption",
             "charging_window_assumptions.data_classification must be synthetic_assumption")
    _require_text(window.get("window_label"), "charging_window_assumptions.window_label")
    _require_text(window.get("preferred_source"), "charging_window_assumptions.preferred_source")
    _require_text(window.get("basis"), "charging_window_assumptions.basis")
    charger_kw = _positive(window.get("charger_input_kw"), "charging_window_assumptions.charger_input_kw")
    efficiency = _number(window.get("charging_efficiency"), "charging_window_assumptions.charging_efficiency")
    _require(0 < efficiency <= 1, "charging_window_assumptions.charging_efficiency must be in (0, 1]")
    duration_h = _number(window.get("window_duration_h"), "charging_window_assumptions.window_duration_h")
    _require(0 < duration_h <= 24, "charging_window_assumptions.window_duration_h must be in (0, 24]")
    window_max_input = _positive(window.get("window_max_input_kwh"),
                                 "charging_window_assumptions.window_max_input_kwh")
    window_max_delivered = _positive(window.get("window_max_delivered_kwh"),
                                     "charging_window_assumptions.window_max_delivered_kwh")
    utilization = _positive(window.get("daily_window_utilization_fraction"),
                            "charging_window_assumptions.daily_window_utilization_fraction")
    _require(isinstance(window.get("fits_single_daily_window"), bool),
             "charging_window_assumptions.fits_single_daily_window must be a boolean")
    _require(_close(window_max_input, charger_kw * duration_h),
             "charging_window_assumptions.window_max_input_kwh does not reconcile")
    _require(_close(window_max_delivered, window_max_input * efficiency),
             "charging_window_assumptions.window_max_delivered_kwh does not reconcile")

    daily = document.get("daily_operating_ledger")
    _require(isinstance(daily, list) and len(daily) == days,
             "daily_operating_ledger must contain exactly one row per day")
    running_delivered = 0.0
    running_input = 0.0
    total_delivered = 0.0
    total_input = 0.0
    total_hours = 0.0
    first_day_input = None
    for index, raw_row in enumerate(daily, 1):
        row = _require_object(raw_row, f"daily_operating_ledger[{index - 1}]")
        _require(row.get("day_index") == index,
                 f"daily_operating_ledger[{index - 1}].day_index must be {index}")
        delivered = _positive(row.get("modeled_delivered_kwh"),
                              f"daily_operating_ledger[{index - 1}].modeled_delivered_kwh")
        hours = _positive(row.get("modeled_operating_hours"),
                          f"daily_operating_ledger[{index - 1}].modeled_operating_hours")
        charger_input = _positive(row.get("modeled_charger_input_kwh"),
                                  f"daily_operating_ledger[{index - 1}].modeled_charger_input_kwh")
        row_cumulative = _positive(row.get("cumulative_delivered_kwh"),
                                   f"daily_operating_ledger[{index - 1}].cumulative_delivered_kwh")
        row_cumulative_input = _positive(row.get("cumulative_charger_input_kwh"),
                                         f"daily_operating_ledger[{index - 1}].cumulative_charger_input_kwh")
        _require(_close(charger_input, delivered / efficiency),
                 f"day {index}: charger input does not reconcile with charging efficiency")
        running_delivered += delivered
        running_input += charger_input
        _require(_close(row_cumulative, running_delivered),
                 f"day {index}: cumulative delivered energy does not reconcile")
        _require(_close(row_cumulative_input, running_input),
                 f"day {index}: cumulative charger input does not reconcile")
        if first_day_input is None:
            first_day_input = charger_input
        total_delivered += delivered
        total_input += charger_input
        total_hours += hours

    _require(_close(utilization, first_day_input / window_max_input),
             "daily_window_utilization_fraction does not reconcile with the daily charger input")
    _require(window["fits_single_daily_window"] == (first_day_input <= window_max_input + 1e-9),
             "fits_single_daily_window does not reconcile with the daily charger input")

    cumulative = _require_object(document.get("cumulative_operating_energy"), "cumulative_operating_energy")
    _require(cumulative.get("ledger_scope") == LEDGER_SCOPE,
             f"cumulative_operating_energy.ledger_scope must be {LEDGER_SCOPE}")
    _require(cumulative.get("energy_unit") == "kWh", "cumulative_operating_energy.energy_unit must be kWh")
    _require(cumulative.get("data_classification") == "synthetic_assumption",
             "cumulative_operating_energy.data_classification must be synthetic_assumption")
    _require(cumulative.get("measured_loader_performance") is False,
             "cumulative_operating_energy.measured_loader_performance must be false")
    _require(cumulative.get("one_time_construction_energy_included") is False,
             "cumulative_operating_energy.one_time_construction_energy_included must be false")
    _require(cumulative.get("construction_energy_ledger_mutated") is False,
             "cumulative_operating_energy.construction_energy_ledger_mutated must be false")
    _require(cumulative.get("day_count") == days,
             "cumulative_operating_energy.day_count must equal days")
    _require_text(cumulative.get("separation_notice"), "cumulative_operating_energy.separation_notice")
    cum_hours = _positive(cumulative.get("modeled_cumulative_operating_hours"),
                          "cumulative_operating_energy.modeled_cumulative_operating_hours")
    cum_delivered = _positive(cumulative.get("modeled_cumulative_delivered_kwh"),
                              "cumulative_operating_energy.modeled_cumulative_delivered_kwh")
    cum_input = _positive(cumulative.get("modeled_cumulative_charger_input_kwh"),
                          "cumulative_operating_energy.modeled_cumulative_charger_input_kwh")
    _require(_close(cum_delivered, total_delivered),
             "cumulative delivered energy does not reconcile with the daily ledger")
    _require(_close(cum_input, total_input),
             "cumulative charger input does not reconcile with the daily ledger")
    _require(_close(cum_hours, total_hours),
             "cumulative operating hours do not reconcile with the daily ledger")

    packages = document.get("work_package_recurring_totals")
    _require(isinstance(packages, list) and packages,
             "work_package_recurring_totals must be a non-empty array")
    seen_ids = set()
    package_daily_energy = 0.0
    package_daily_hours = 0.0
    package_cumulative_energy = 0.0
    package_cumulative_hours = 0.0
    for index, raw_row in enumerate(packages):
        row = _require_object(raw_row, f"work_package_recurring_totals[{index}]")
        cycle_id = row.get("cycle_id")
        _require(isinstance(cycle_id, str) and CYCLE_ID_RE.fullmatch(cycle_id) and cycle_id not in seen_ids,
                 f"work_package_recurring_totals[{index}].cycle_id is invalid or duplicate")
        seen_ids.add(cycle_id)
        _require(row.get("domain") in ALLOWED_DOMAINS,
                 f"work_package_recurring_totals[{index}].domain is not recognized")
        _require(row.get("cadence_unit") in ALLOWED_CADENCE_UNITS,
                 f"work_package_recurring_totals[{index}].cadence_unit is not recognized")
        daily_energy = _positive(row.get("modeled_daily_energy_kwh"),
                                 f"work_package_recurring_totals[{index}].modeled_daily_energy_kwh")
        daily_package_hours = _positive(row.get("modeled_daily_operating_hours"),
                                        f"work_package_recurring_totals[{index}].modeled_daily_operating_hours")
        cumulative_energy = _positive(row.get("modeled_cumulative_energy_kwh"),
                                      f"work_package_recurring_totals[{index}].modeled_cumulative_energy_kwh")
        cumulative_package_hours = _positive(row.get("modeled_cumulative_operating_hours"),
                                             f"work_package_recurring_totals[{index}].modeled_cumulative_operating_hours")
        _require(_close(cumulative_energy, daily_energy * days),
                 f"package {cycle_id}: cumulative energy must equal daily energy times days")
        _require(_close(cumulative_package_hours, daily_package_hours * days),
                 f"package {cycle_id}: cumulative hours must equal daily hours times days")
        package_daily_energy += daily_energy
        package_daily_hours += daily_package_hours
        package_cumulative_energy += cumulative_energy
        package_cumulative_hours += cumulative_package_hours
    _require(_close(cum_delivered, package_daily_energy * days, AGGREGATE_TOL),
             "work_package_recurring_totals daily energy does not reconcile with the cumulative ledger")
    _require(_close(cum_hours, package_daily_hours * days, AGGREGATE_TOL),
             "work_package_recurring_totals daily hours do not reconcile with the cumulative ledger")
    _require(_close(cum_delivered, package_cumulative_energy, AGGREGATE_TOL),
             "work_package_recurring_totals cumulative energy does not reconcile with the cumulative ledger")
    _require(_close(cum_hours, package_cumulative_hours, AGGREGATE_TOL),
             "work_package_recurring_totals cumulative hours do not reconcile with the cumulative ledger")

    rollup = _require_object(document.get("human_gate_rollup"), "human_gate_rollup")
    _require(rollup.get("human_gates_resolved") == 0,
             "human_gate_rollup.human_gates_resolved must stay 0")
    _require(rollup.get("all_human_gates_unresolved") is True,
             "human_gate_rollup.all_human_gates_unresolved must stay true")
    _require(rollup.get("human_gates_total") == len(CANONICAL_GATE_IDS),
             f"human_gate_rollup.human_gates_total must be {len(CANONICAL_GATE_IDS)}")
    gate_ids = rollup.get("unresolved_human_gate_ids")
    _require(isinstance(gate_ids, list) and gate_ids == list(CANONICAL_GATE_IDS),
             "human_gate_rollup must carry all 15 BG-* gates UNRESOLVED")
    _require(rollup.get("days_reviewed") == days, "human_gate_rollup.days_reviewed must equal days")
    _require_text(rollup.get("rollup_notice"), "human_gate_rollup.rollup_notice")

    declared = []
    for path, key, value in _walk(document):
        if key in LINKAGE_KEYS:
            _require(isinstance(value, str) and BW_ID_RE.fullmatch(value),
                     f"{path}: workPackageId must match BW-###")
            declared.append({"path": path, "work_package_id": value})
    if declared:
        _require(register_supplied,
                 "workPackageId linkage is declared but no work-breakdown register was supplied, "
                 "so the linkage is uncheckable")
        unknown = [item for item in declared if item["work_package_id"] not in register_ids]
        if unknown:
            raise _Rejected(
                f"{unknown[0]['path']}: work package {unknown[0]['work_package_id']} is absent "
                "from the supplied work-breakdown register"
            )
        linkage_status = "verified"
    else:
        linkage_status = "not_declared"

    return {
        "days": days,
        "daily_row_count": len(daily),
        "work_package_count": len(packages),
        "expected_pin": expected_pin,
        "cumulative": {
            "modeled_cumulative_operating_hours": cum_hours,
            "modeled_cumulative_delivered_kwh": cum_delivered,
            "modeled_cumulative_charger_input_kwh": cum_input,
        },
        "charging_window": {
            "window_label": window["window_label"],
            "charger_input_kw": charger_kw,
            "charging_efficiency": efficiency,
            "window_max_input_kwh": window_max_input,
            "daily_window_utilization_fraction": utilization,
            "fits_single_daily_window": window["fits_single_daily_window"],
        },
        "human_gate_rollup": {
            "human_gates_total": len(CANONICAL_GATE_IDS),
            "human_gates_resolved": 0,
            "all_human_gates_unresolved": True,
            "unresolved_gate_ids": list(CANONICAL_GATE_IDS),
        },
        "work_package_linkage": {
            "status": linkage_status,
            "declared": declared,
            "register_supplied": bool(register_supplied),
            "register_package_count": len(register_ids) if register_ids is not None else None,
        },
    }


def _boundary_flags():
    return {
        "manufacturing_release": False,
        "physical_operation_authorized": False,
        "eligible_for_fabrication": False,
        "human_review_required": True,
        "limitations": LIMITATIONS,
    }


def audit_operating_cycles(cycles_path, manifest_path, work_breakdown_path=None):
    """Audit one reviewed operating-cycles/1 export against supplied manifest and register bytes."""
    paths = [("cycles", Path(cycles_path)), ("manifest", Path(manifest_path))]
    if work_breakdown_path is not None:
        paths.append(("work_breakdown", Path(work_breakdown_path)))
    inputs = [
        {"role": role, "path": str(path), "present": path.is_file(), "sha256": None}
        for role, path in paths
    ]
    missing = [row["role"] for row in inputs if not row["present"]]
    if missing:
        return {
            "schema": AUDIT_SCHEMA,
            "status": "deferred",
            "scope": "simulation_only",
            "blockers": [f"operating_cycles:{role}_missing" for role in missing],
            "missing_inputs": missing,
            "inputs": inputs,
            "notice": NOTICE,
            **_boundary_flags(),
        }
    document, cycles_hash = _read_document(paths[0][1], "operating-cycles document")
    manifest_hash = hashlib.sha256(paths[1][1].read_bytes()).hexdigest()
    register_ids = None
    register_hash = None
    if work_breakdown_path is not None:
        raw = paths[2][1].read_bytes()
        register_hash = hashlib.sha256(raw).hexdigest()
        register_ids = _register_package_ids(raw)
    digests = {
        "cycles_sha256": cycles_hash,
        "manifest_sha256": manifest_hash,
        "work_breakdown_sha256": register_hash,
    }
    try:
        outcome = _audit(document, manifest_hash, register_ids, work_breakdown_path is not None)
    except _Rejected as error:
        return {
            "schema": AUDIT_SCHEMA,
            "status": "blocked",
            "scope": "simulation_only",
            "blockers": [f"operating_cycles:{error}"],
            **digests,
            "notice": NOTICE,
            **_boundary_flags(),
        }
    except (KeyError, TypeError, IndexError, OverflowError) as error:
        return {
            "schema": AUDIT_SCHEMA,
            "status": "blocked",
            "scope": "simulation_only",
            "blockers": [f"operating_cycles:malformed document structure: {error!r}"],
            **digests,
            "notice": NOTICE,
            **_boundary_flags(),
        }
    return {
        "schema": AUDIT_SCHEMA,
        "status": "pass",
        "scope": "simulation_only",
        "blockers": [],
        **digests,
        "days": outcome["days"],
        "daily_row_count": outcome["daily_row_count"],
        "work_package_count": outcome["work_package_count"],
        "cumulative_operating_energy": outcome["cumulative"],
        "component_manifest_pin": {
            "export_id": PIN_EXPORT_ID,
            "expected_sha256": outcome["expected_pin"],
            "actual_sha256": manifest_hash,
            "verified": True,
        },
        "charging_window_assumptions": outcome["charging_window"],
        "human_gate_rollup": outcome["human_gate_rollup"],
        "work_package_linkage": outcome["work_package_linkage"],
        "one_time_construction_energy_included": False,
        "construction_energy_ledger_mutated": False,
        "notice": NOTICE,
        **_boundary_flags(),
    }
