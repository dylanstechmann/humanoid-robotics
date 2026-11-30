"""Independently audit a synthetic farm storm-sequence receipt as bounded bookkeeping.

The audit re-derives the receipt's per-day energy, backlog and stock arithmetic from
the supplied receipt, sequence-input and component-manifest bytes. Receipts that
declare missing task records are rejected as incomplete rather than accepted as
zero-work. The audit does not replay farm physics, authenticate the producer or
verify the producer's ``base_scenario`` configuration bytes;
``base_scenario_bytes_verified`` therefore stays false and no pass verdict
authorizes equipment or operations.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .task import TaskContractError

AUDIT_SCHEMA = "humanoid-robotics/storm-receipt-audit/1"
RECEIPT_SCHEMA = "synthetic-farm-storm-sequence/1"
SEQUENCE_SCHEMA = "synthetic-farm-storm-sequence-input/1"
TOL = 1e-7
LIMITATIONS = (
    "Bookkeeping and input-byte consistency only; no authenticity, independent "
    "farm-physics replay, interval surplus reconstruction, equipment capability, "
    "task completion or site readiness is established."
)


class _Rejected(ValueError):
    """Internal: a receipt check failed, so the audit reports blocked."""

    def __init__(self, message, *, missing_record_days=None):
        super().__init__(message)
        self.missing_record_days = missing_record_days or []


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


def _number(value, field):
    _require(
        type(value) in (int, float) and math.isfinite(value) and value >= 0,
        f"{field}: expected finite nonnegative number",
    )
    return value


def _equal(actual, expected, field):
    _number(actual, field)
    _number(expected, field + " expected")
    _require(
        math.isclose(actual, expected, rel_tol=0, abs_tol=TOL),
        f"{field}: {actual} != {expected}",
    )


def _intervals(rows, window, power, label, capped=False):
    _require(isinstance(rows, list), f"{label}.intervals: expected list")
    previous_end, previous_index = -1, -1
    requested = credited = 0.0
    for row in rows:
        idx, start, end = row["interval_index"], row["start_minute"], row["end_minute"]
        _require(
            type(idx) is int
            and idx > previous_index
            and type(start) is int
            and type(end) is int
            and window[0] <= start < end <= window[1]
            and start >= previous_end,
            f"{label}: invalid or unordered interval",
        )
        previous_index, previous_end = idx, end
        _require(type(row["grid_available"]) is bool, f"{label}: invalid grid flag")
        req = _number(row["requested_kwh"], label + ".requested_kwh")
        credit = _number(row["credited_kwh"], label + ".credited_kwh")
        avail = _number(row["available_before_task_kwh"], label + ".available_before_task_kwh")
        _number(row["interval_remaining_curtailed_after_kwh"],
                label + ".interval_remaining_curtailed_after_kwh")
        _require(req <= power * (end - start) / 60 + TOL,
                 f"{label}: interval request exceeds window power")
        if not capped:
            _equal(req, power * (end - start) / 60, label + ".interval request")
        _require(credit <= min(req, avail) + TOL, f"{label}: excessive interval credit")
        _equal(row["unserved_kwh"], req - credit, label + ".interval unserved")
        requested += req
        credited += credit
    return requested, credited


def _audit(receipt, sequence, manifest, sequence_hash, manifest_hash):
    _require(
        isinstance(receipt, dict) and isinstance(sequence, dict) and isinstance(manifest, dict),
        "receipt, sequence and manifest must be JSON objects",
    )
    _require(
        receipt.get("schema") == RECEIPT_SCHEMA and receipt.get("scope") == "simulation_only",
        "receipt schema or scope",
    )
    for key in ("below_grade_rooms", "physical_operation_authorized", "agronomic_claim_allowed",
                "measured_field_performance"):
        _require(receipt.get(key) is False, f"{key} must be false")
    _require(sequence.get("schema") == SEQUENCE_SCHEMA, "sequence schema")
    receipt_sequence = receipt.get("sequence")
    _require(
        isinstance(receipt_sequence, dict) and receipt_sequence.get("input_sha256") == sequence_hash,
        "sequence digest mismatch",
    )
    receipt_component = receipt.get("component")
    _require(
        isinstance(receipt_component, dict)
        and receipt_component.get("component_manifest_sha256") == manifest_hash,
        "component manifest digest mismatch",
    )
    for key, expected in (
        ("schemaVersion", "1.0.0"),
        ("exportId", "BUNKER-01-COMPONENT-MANIFEST"),
        ("exportType", "SYNTHETIC_COMPONENT_MANIFEST_EXPORT"),
        ("projectId", "BUNKER-01"),
        ("status", "SYNTHETIC_UNREVIEWED"),
        ("constructionAuthorized", False),
        ("physicalValidationPerformed", False),
        ("habitatDailyOperatingDemandIncluded", False),
    ):
        _require(type(manifest.get(key)) is type(expected) and manifest.get(key) == expected,
                 "manifest " + key)
    _require(isinstance(manifest.get("components"), list), "manifest components: expected list")
    components = [component for component in manifest["components"]
                  if isinstance(component, dict) and component.get("componentId") == "BF-001"]
    _require(len(components) == 1, "manifest BF-001 identity")
    component = components[0]
    _require(
        component.get("name") == "OCE-CTL-01"
        and component.get("kind") == "fleet_entry"
        and isinstance(component.get("revision"), str)
        and component["revision"].strip(),
        "manifest fleet identity",
    )
    _require(
        receipt_component.get("component_id") == "BF-001"
        and receipt_component.get("name") == component["name"]
        and receipt_component.get("revision") == component["revision"],
        "receipt fleet identity",
    )

    days = receipt.get("days")
    inputs = sequence.get("days")
    _require(
        isinstance(days, list) and isinstance(inputs, list)
        and 1 <= len(days) <= 14 and len(days) == len(inputs),
        "day count",
    )
    totals = receipt.get("totals")
    _require(
        type(receipt_sequence.get("day_count")) is int
        and receipt_sequence["day_count"] == len(days)
        and isinstance(totals, dict)
        and type(totals.get("day_count")) is int
        and totals["day_count"] == len(days),
        "day counts disagree",
    )
    labels = []
    for index, source in enumerate(inputs):
        _require(isinstance(source, dict), f"sequence.days[{index}]: expected object")
        labels.append(source.get("label"))
    _require(receipt_sequence.get("labels") == labels, "sequence labels")

    missing_record_days = []
    for index, day in enumerate(days, 1):
        if not isinstance(day, dict):
            continue
        status = day.get("yard_tasks_status")
        if status is not None and status not in ("declared", "declared_empty", "missing"):
            raise _Rejected(f"day {index}: unrecognized yard_tasks_status {status!r}")
        if status == "missing":
            missing_record_days.append({"day_index": index, "label": day.get("label")})
    totals_marked_incomplete = isinstance(totals, dict) and (
        totals.get("yard_totals_complete") is False
        or "yard_task_records_missing" in totals
    )
    if missing_record_days or totals_marked_incomplete:
        raise _Rejected(
            "receipt declares missing task records; totals are incomplete",
            missing_record_days=missing_record_days,
        )

    seen, queue, roles = set(), [], {}
    sums = dict.fromkeys(
        ("yard_requested_kwh", "yard_credited_kwh", "yard_unserved_kwh", "backlog_recredited_kwh",
         "newly_deferred_kwh", "solar_curtailed_kwh", "shed_critical_kwh", "shed_noncritical_kwh"),
        0.0,
    )
    for index, (day, source) in enumerate(zip(days, inputs), 1):
        _require(isinstance(day, dict), f"receipt.days[{index - 1}]: expected object")
        label = f"day {index}"
        _require(
            type(day["day_index"]) is int
            and day["day_index"] == index
            and day["label"] == source["label"],
            label + ": order or label",
        )
        overrides = day["scenario_overrides"]
        _require(
            overrides["makeup_outage"] == source.get("makeup_outage")
            and overrides["grid_available_override"] is ("grid_available_by_interval" in source)
            and overrides["solar_override"] is ("solar_power_kw_by_interval" in source),
            label + ": overrides",
        )
        for key in ("battery_charge_kwh", "water_stock_l"):
            _number(day["state_carry_in"][key], label + " carry in " + key)
            _number(day["state_carry_out"][key], label + " carry out " + key)
            if index > 1:
                _equal(day["state_carry_in"][key], days[index - 2]["state_carry_out"][key],
                       label + " carry " + key)
        _equal(day["water_summary"]["final_stock_l"], day["state_carry_out"]["water_stock_l"],
               label + " water closing")

        task_rows, source_tasks = day["yard_tasks"], source.get("yard_tasks", [])
        _require(len(task_rows) == len(source_tasks), label + ": task count")
        new_queue = []
        for row, task in zip(task_rows, source_tasks):
            tid = task["task_id"]
            _require(isinstance(tid, str) and tid and tid not in seen,
                     label + ": duplicate task")
            seen.add(tid)
            for key in ("task_id", "role_class", "component_id", "zone", "charger_id"):
                _require(row.get(key) == task.get(key), label + ": task " + key)
            window = [task["start_minute"], task["end_minute"]]
            _require(
                all(type(value) is int for value in window)
                and 0 <= window[0] < window[1] <= 1440
                and row["window_minutes"] == window,
                label + ": task window",
            )
            power = _number(task["power_kw"], label + " power")
            _require(power > 0, label + ": positive power required")
            _equal(row["power_kw"], power, label + " power")
            requested, credited = _intervals(row["intervals"], window, power, label + " " + tid)
            _equal(requested, power * (window[1] - window[0]) / 60, label + " full window")
            _equal(row["requested_kwh"], requested, label + " task requested")
            _equal(row["credited_kwh"], credited, label + " task credited")
            _equal(row["unserved_kwh"], requested - credited, label + " task unserved")
            _require(
                type(row["fully_served_by_curtailed_solar"]) is bool
                and row["fully_served_by_curtailed_solar"] == ((requested - credited) <= 1e-9),
                label + " served flag",
            )
            for key, value in (("yard_requested_kwh", requested), ("yard_credited_kwh", credited),
                               ("yard_unserved_kwh", requested - credited)):
                sums[key] += value
            role = roles.setdefault(task["role_class"], {
                "requested_kwh": 0.0,
                "credited_kwh": 0.0,
                "unserved_kwh": 0.0,
                "backlog_recredited_kwh": 0.0,
            })
            role["requested_kwh"] += requested
            role["credited_kwh"] += credited
            role["unserved_kwh"] += requested - credited
            if requested - credited > 1e-9:
                new_queue.append({"id": tid, "origin": index, "owed": requested - credited,
                                  "window": window, "power": power, "role": task["role_class"]})

        backlog = day["backlog"]
        _equal(backlog["opening_kwh"], sum(q["owed"] for q in queue), label + " backlog opening")
        _require(len(backlog["entries"]) == len(queue), label + ": backlog queue count")
        remaining, recredited = [], 0.0
        for entry, prior in zip(backlog["entries"], queue):
            _require(
                entry["task_id"] == prior["id"]
                and type(entry["origin_day_index"]) is int
                and entry["origin_day_index"] == prior["origin"],
                label + ": backlog FIFO identity",
            )
            _equal(entry["opening_owed_kwh"], prior["owed"], label + " entry opening")
            requested, credited = _intervals(entry["intervals"], prior["window"], prior["power"],
                                             label + " backlog " + prior["id"], capped=True)
            _require(requested <= prior["owed"] + TOL, label + ": backlog requested exceeds debt")
            _equal(entry["recredited_kwh"], credited, label + " entry credit")
            _equal(entry["closing_owed_kwh"], prior["owed"] - credited, label + " entry closing")
            recredited += credited
            roles[prior["role"]]["backlog_recredited_kwh"] += credited
            if prior["owed"] - credited > 1e-9:
                remaining.append({**prior, "owed": prior["owed"] - credited})
        queue = remaining + new_queue
        _equal(backlog["recredited_kwh"], recredited, label + " backlog credit")
        _equal(backlog["newly_deferred_kwh"], sum(q["owed"] for q in new_queue),
               label + " newly deferred")
        _equal(backlog["closing_kwh"], sum(q["owed"] for q in queue), label + " backlog closing")
        sums["backlog_recredited_kwh"] += recredited
        sums["newly_deferred_kwh"] += sum(q["owed"] for q in new_queue)
        for key in ("solar_curtailed_kwh", "shed_critical_kwh", "shed_noncritical_kwh"):
            sums[key] += _number(day["energy_summary"][key], label + " " + key)
        _require(
            sum(row["credited_kwh"] for row in task_rows) + recredited
            <= day["energy_summary"]["solar_curtailed_kwh"] + TOL,
            label + ": credit exceeds daily curtailed energy",
        )

    for key, value in sums.items():
        _equal(totals[key], value, "total " + key)
    _equal(totals["final_backlog_kwh"], sum(q["owed"] for q in queue), "final backlog")
    _equal(totals["final_battery_charge_kwh"], days[-1]["state_carry_out"]["battery_charge_kwh"],
           "final battery")
    _equal(totals["final_water_stock_l"], days[-1]["state_carry_out"]["water_stock_l"],
           "final water")
    return {"days": len(days), "roles": roles, "final_backlog_kwh": sum(q["owed"] for q in queue)}


def _boundary_flags():
    return {
        "base_scenario_bytes_verified": False,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
        "eligible_for_fabrication": False,
        "human_review_required": True,
        "limitations": LIMITATIONS,
    }


def audit_storm_receipt(receipt_path, sequence_path, manifest_path):
    """Audit one synthetic farm storm-sequence receipt against the supplied input bytes."""
    paths = (
        ("receipt", Path(receipt_path)),
        ("sequence", Path(sequence_path)),
        ("manifest", Path(manifest_path)),
    )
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
            "blockers": [f"storm_receipt:{role}_missing" for role in missing],
            "missing_inputs": missing,
            "inputs": inputs,
            **_boundary_flags(),
        }
    receipt, receipt_hash = _read_document(paths[0][1], "receipt")
    sequence, sequence_hash = _read_document(paths[1][1], "sequence")
    manifest, manifest_hash = _read_document(paths[2][1], "manifest")
    digests = {
        "receipt_sha256": receipt_hash,
        "sequence_sha256": sequence_hash,
        "manifest_sha256": manifest_hash,
    }
    try:
        outcome = _audit(receipt, sequence, manifest, sequence_hash, manifest_hash)
    except _Rejected as error:
        blocked = {
            "schema": AUDIT_SCHEMA,
            "status": "blocked",
            "scope": "simulation_only",
            "blockers": [f"storm_receipt:{error}"],
            **digests,
            **_boundary_flags(),
        }
        if error.missing_record_days:
            blocked["missing_task_record_days"] = error.missing_record_days
        return blocked
    except (KeyError, TypeError, IndexError, OverflowError) as error:
        return {
            "schema": AUDIT_SCHEMA,
            "status": "blocked",
            "scope": "simulation_only",
            "blockers": [f"storm_receipt:malformed document structure: {error!r}"],
            **digests,
            **_boundary_flags(),
        }
    return {
        "schema": AUDIT_SCHEMA,
        "status": "pass",
        "scope": "simulation_only",
        "blockers": [],
        **digests,
        "days": outcome["days"],
        "roles": outcome["roles"],
        "final_backlog_kwh": outcome["final_backlog_kwh"],
        **_boundary_flags(),
    }
