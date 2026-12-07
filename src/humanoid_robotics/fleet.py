"""Audit aggregate synthetic fleet coverage against the pinned sibling survey fixtures."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys

from .custody import _scan_forbidden_flags
from .strict_json import loads_strict
from .task import (
    SHA256_RE,
    TaskContractError,
    _list,
    _number,
    _object,
    _safe_project_path,
    _text,
)

SCHEMA = "follow-me-synthetic-fleet-coverage/1"
AUDIT_SCHEMA = "humanoid-robotics/fleet-audit/1"
DRONE_PROJECT = "follow-me-drone-agent"
VEHICLE_IDS = ("synthetic-vehicle-01", "synthetic-vehicle-02", "synthetic-vehicle-03")
FIXTURE_IDS = (
    "bunker-corridor-survey",
    "bunker-corridor-gap-survey",
    "farm-screenhouse-yard-survey",
)
PROBE_TIMEOUT_S = 60

_DRONE_PROBE = r'''
import hashlib
import json
import sys

from follow_me import survey_receipt as sr

fixture_id = sys.argv[1]
name = next(
    (key for key, spec in sr.FIXTURES.items() if spec.fixture_id == fixture_id),
    None,
)
if name is None:
    raise SystemExit("unknown fixture id: " + fixture_id)
receipt = sr.survey_receipt(name)
evidence = sr.survey_evidence(receipt)


def rendered(document):
    return (json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


print(json.dumps({
    "fixture_id": fixture_id,
    "fixture_filename": sr.FIXTURES[name].filename,
    "receipt_sha256": hashlib.sha256(rendered(receipt)).hexdigest(),
    "evidence_sha256": hashlib.sha256(rendered(evidence)).hexdigest(),
}, sort_keys=True))
'''


def _replay_digests(workspace, fixture_id):
    """Recompute one fixture's receipt and evidence digests via the sibling replay module."""
    drone_root = Path(workspace).resolve() / DRONE_PROJECT
    env = dict(os.environ)
    env["PYTHONPATH"] = str(drone_root / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    try:
        completed = subprocess.run(
            [sys.executable, "-B", "-c", _DRONE_PROBE, fixture_id],
            cwd=drone_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        result = loads_strict(completed.stdout, "drone probe output", TaskContractError)
    except TaskContractError:
        return None
    if not isinstance(result, dict) or result.get("fixture_id") != fixture_id:
        return None
    return result


def _normalized_fixture_sha256(path):
    raw = path.read_bytes()
    canonical = raw.replace(b"\r\n", b"\n")
    if b"\r" in canonical:
        return None
    return hashlib.sha256(canonical).hexdigest()


def _integer(value, field, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TaskContractError(f"{field} must be an integer")
    if value < minimum:
        raise TaskContractError(f"{field} must be at least {minimum}")
    return value


def _digest_matches(vehicle, key, recomputed, vehicle_id, blockers):
    declared = vehicle.get(key)
    if not isinstance(declared, str) or not SHA256_RE.fullmatch(declared):
        blockers.append(f"fleet:{key}_invalid:{vehicle_id}")
        return None
    if declared != recomputed:
        blockers.append(f"fleet:{key}_mismatch:{vehicle_id}")
        return False
    return True


def audit_fleet(document, workspace):
    """Audit one aggregate synthetic fleet manifest against the sibling survey fixtures."""
    document = _object(document, "fleet manifest")
    if document.get("schema") != SCHEMA:
        raise TaskContractError(f"schema must be {SCHEMA}")

    blockers = _scan_forbidden_flags(document)
    if document.get("synthetic") is not True:
        blockers.append("fleet:synthetic_must_be_true")
    if document.get("aggregate_only_scope") is not True:
        blockers.append("fleet:aggregate_only_scope_must_be_true")
    for flag in ("controls_robot_or_flight", "resolves_human_gate",
                 "physical_operation_authorized", "fleet_autonomy_validated"):
        if document.get(flag) is not False:
            blockers.append(f"fleet:{flag}_must_be_false")
    scope = document.get("scope")
    if not isinstance(scope, str) or not scope.strip():
        blockers.append("fleet:scope_missing")
    threshold = _number(document.get("gap_threshold_s"), "gap_threshold_s", minimum=0.000001)

    vehicles = _list(document.get("vehicles"), "vehicles")
    if len(vehicles) != len(FIXTURE_IDS):
        blockers.append("fleet:vehicle_count_mismatch")

    records = []
    seen_vehicle_ids = []
    seen_fixture_ids = []
    for index, raw_vehicle in enumerate(vehicles):
        vehicle = _object(raw_vehicle, f"vehicles[{index}]")
        vehicle_id = _text(vehicle.get("vehicle_id"), f"vehicles[{index}].vehicle_id")
        fixture_id = _text(vehicle.get("fixture_id"), f"vehicles[{index}].fixture_id")
        seen_vehicle_ids.append(vehicle_id)
        seen_fixture_ids.append(fixture_id)
        if vehicle.get("aggregate_only_scope") is not True:
            blockers.append(f"fleet:aggregate_only_scope_must_be_true:{vehicle_id}")

        fixes = _integer(vehicle.get("fixes"), f"vehicles[{index}].fixes")
        skipped = _integer(vehicle.get("skipped"), f"vehicles[{index}].skipped")
        if skipped > fixes:
            blockers.append(f"fleet:skipped_exceeds_fixes:{vehicle_id}")
        duration_s = _number(vehicle.get("duration_s"), f"vehicles[{index}].duration_s")
        max_gap = _number(vehicle.get("max_inter_fix_gap_s"),
                          f"vehicles[{index}].max_inter_fix_gap_s")
        gap_count = _integer(vehicle.get("gap_count_over_threshold"),
                             f"vehicles[{index}].gap_count_over_threshold")
        vehicle_threshold = _number(vehicle.get("gap_threshold_s"),
                                    f"vehicles[{index}].gap_threshold_s", minimum=0.000001)
        if vehicle_threshold != threshold:
            blockers.append(f"fleet:gap_threshold_mismatch:{vehicle_id}")

        coverage_confirmed = vehicle.get("coverage_confirmed")
        has_unlocated_skips = vehicle.get("has_unlocated_skips")
        if coverage_confirmed is not (skipped == 0):
            blockers.append(f"fleet:coverage_confirmed_must_track_skips:{vehicle_id}")
        if has_unlocated_skips is not (skipped > 0):
            blockers.append(f"fleet:has_unlocated_skips_must_track_skips:{vehicle_id}")
        if has_unlocated_skips is True and coverage_confirmed is not False:
            blockers.append(f"fleet:gap_vehicle_must_stay_unconfirmed:{vehicle_id}")

        probe = _replay_digests(workspace, fixture_id) if fixture_id in FIXTURE_IDS else None
        if probe is None:
            blockers.append(f"fleet:replay_recompute_failed:{fixture_id}")
            receipt_matches = evidence_matches = None
        else:
            receipt_matches = _digest_matches(vehicle, "receipt_sha256",
                                              probe.get("receipt_sha256"), vehicle_id, blockers)
            evidence_matches = _digest_matches(vehicle, "evidence_sha256",
                                               probe.get("evidence_sha256"), vehicle_id, blockers)

        gpx_filename = probe.get("fixture_filename") if probe else f"{fixture_id}.gpx"
        gpx_path = _safe_project_path(
            workspace, DRONE_PROJECT, f"examples/{gpx_filename}", f"vehicles[{index}].gpx"
        )
        gpx_matches = None
        if not gpx_path.is_file():
            blockers.append(f"fleet:gpx_fixture_missing:{fixture_id}")
        else:
            recomputed_gpx = _normalized_fixture_sha256(gpx_path)
            if recomputed_gpx is None:
                blockers.append(f"fleet:gpx_fixture_bare_cr:{fixture_id}")
            else:
                gpx_matches = _digest_matches(vehicle, "gpx_sha256", recomputed_gpx,
                                              vehicle_id, blockers)

        records.append({
            "vehicle_id": vehicle_id,
            "fixture_id": fixture_id,
            "coverage_confirmed": coverage_confirmed is True,
            "has_unlocated_skips": has_unlocated_skips is True,
            "fixes": fixes,
            "skipped": skipped,
            "duration_s": duration_s,
            "gap_count_over_threshold": gap_count,
            "max_inter_fix_gap_s": max_gap,
            "receipt_sha256_matches": receipt_matches,
            "evidence_sha256_matches": evidence_matches,
            "gpx_sha256_matches": gpx_matches,
        })

    if tuple(seen_vehicle_ids) != VEHICLE_IDS:
        blockers.append("fleet:vehicle_ids_mismatch")
    if tuple(seen_fixture_ids) != FIXTURE_IDS:
        blockers.append("fleet:fixture_ids_mismatch")

    totals = _object(document.get("fleet_totals"), "fleet_totals")
    recomputed = {
        "vehicle_count": len(records),
        "fixes": sum(record["fixes"] for record in records),
        "skipped": sum(record["skipped"] for record in records),
        "duration_s": round(sum(record["duration_s"] for record in records), 3),
        "gap_count_over_threshold": sum(record["gap_count_over_threshold"] for record in records),
        "max_inter_fix_gap_s": max((record["max_inter_fix_gap_s"] for record in records),
                                   default=0.0),
        "vehicles_with_unlocated_skips": sum(
            1 for record in records if record["has_unlocated_skips"] is True),
        "vehicles_coverage_confirmed": sum(
            1 for record in records if record["coverage_confirmed"] is True),
    }
    arithmetic_verified = True
    for key, expected in recomputed.items():
        declared = totals.get(key)
        if declared != expected:
            blockers.append(f"fleet_totals:{key}_mismatch")
            arithmetic_verified = False

    deduped = list(dict.fromkeys(blockers))
    return {
        "schema": AUDIT_SCHEMA,
        "status": "eligible_for_symbolic_rehearsal" if not deduped else "blocked",
        "blockers": deduped,
        "vehicles": records,
        "fleet_totals": {
            "declared": totals,
            "recomputed": recomputed,
            "arithmetic_verified": arithmetic_verified,
        },
        "controls_robot_or_flight": False,
        "resolves_human_gate": False,
        "physical_operation_authorized": False,
        "fleet_autonomy_validated": False,
    }
