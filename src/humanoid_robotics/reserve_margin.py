"""Audit a synthetic habitat reserve-margin export for descriptive rehearsal bookkeeping."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath

from .custody import _scan_forbidden_flags
from .task import (
    SHA256_RE,
    TaskContractError,
    _list,
    _number,
    _object,
    _safe_project_path,
    _text,
)

SCHEMA = "synthetic-habitat-reserve-margin/1"
AUDIT_SCHEMA = "humanoid-robotics/reserve-margin-audit/1"
HABITAT_PROJECT = "habitat-resource-sandbox"
SHARED_BUS_PROFILE_ARTIFACT = "examples/compound-stress/shared-bus-profiles.json"
SOURCE_SCHEMA = "synthetic-habitat-site-comparison/1"
SCOPE_STATUS = "synthetic_reserve_margin_export"
SUPPORT_RESOURCES = ("energy_kwh", "water_l", "food_kg")
CLAIM_KEY_MARKERS = ("habitability", "sustainability")


def _optional_hour(value, field):
    if value is None:
        return None
    return _number(value, field)


def _integer(value, field, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TaskContractError(f"{field} must be an integer")
    if value < minimum:
        raise TaskContractError(f"{field} must be at least {minimum}")
    return value


def _scan_claim_flags(node, path="$", hits=None):
    if hits is None:
        hits = []
    if isinstance(node, dict):
        for key, value in node.items():
            child_path = f"{path}.{key}"
            if any(marker in key for marker in CLAIM_KEY_MARKERS) and value is True:
                hits.append(f"claim_flag_true:{child_path}")
            _scan_claim_flags(value, child_path, hits)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _scan_claim_flags(item, f"{path}[{index}]", hits)
    return hits


def _audit_power_coupled(node, index, blockers):
    node = _object(node, f"sites[{index}].power_coupled")
    prefix = f"sites[{index}].power_coupled"
    if "water" in node:
        water = _object(node["water"], f"{prefix}.water")
        _number(water.get("unmet_l"), f"{prefix}.water.unmet_l")
        _optional_hour(water.get("first_shortfall_hour"), f"{prefix}.water.first_shortfall_hour")
        _number(water.get("final_stock_l"), f"{prefix}.water.final_stock_l")
    if "food" in node:
        food = _object(node["food"], f"{prefix}.food")
        _number(food.get("unmet_kg"), f"{prefix}.food.unmet_kg")
        _optional_hour(food.get("first_shortfall_hour"), f"{prefix}.food.first_shortfall_hour")
        _number(food.get("final_stock_kg"), f"{prefix}.food.final_stock_kg")
    if "air" in node:
        air = _object(node["air"], f"{prefix}.air")
        _optional_hour(air.get("first_co2_crossing_hour"), f"{prefix}.air.first_co2_crossing_hour")
        _optional_hour(air.get("first_o2_crossing_hour"), f"{prefix}.air.first_o2_crossing_hour")
        _number(air.get("max_co2_kg"), f"{prefix}.air.max_co2_kg")
        _number(air.get("unscrubbed_co2_kg_from_power"),
                f"{prefix}.air.unscrubbed_co2_kg_from_power")
    if "thermal" in node:
        thermal = _object(node["thermal"], f"{prefix}.thermal")
        _optional_hour(thermal.get("first_temp_crossing_hour"),
                       f"{prefix}.thermal.first_temp_crossing_hour")
        _number(thermal.get("max_temp_c"), f"{prefix}.thermal.max_temp_c")
        _number(thermal.get("min_temp_c"), f"{prefix}.thermal.min_temp_c")
        _number(thermal.get("unrejected_heat_kwh_from_power"),
                f"{prefix}.thermal.unrejected_heat_kwh_from_power")


def _audit_site(raw_site, index, blockers):
    site = _object(raw_site, f"sites[{index}]")
    prefix = f"sites[{index}]"
    scenario = _text(site.get("scenario"), f"{prefix}.scenario")

    shared = _object(site.get("shared_bus"), f"{prefix}.shared_bus")
    if shared.get("spare_deliveries_enabled") is not False:
        blockers.append(f"reserve_margin:{prefix}:spare_deliveries_must_be_disabled")
    capacity = _number(shared.get("storage_capacity_kwh"), f"{prefix}.shared_bus.storage_capacity_kwh")
    headroom = _number(shared.get("storage_headroom_at_worst_interval_kwh"),
                       f"{prefix}.shared_bus.storage_headroom_at_worst_interval_kwh")
    minimum_end = _number(shared.get("minimum_storage_end_kwh"),
                          f"{prefix}.shared_bus.minimum_storage_end_kwh")
    _optional_hour(shared.get("worst_interval_start_hour"),
                   f"{prefix}.shared_bus.worst_interval_start_hour")
    _optional_hour(shared.get("minimum_storage_start_hour"),
                   f"{prefix}.shared_bus.minimum_storage_start_hour")
    _number(shared.get("storage_overflow_kwh"), f"{prefix}.shared_bus.storage_overflow_kwh")
    _optional_hour(shared.get("first_unserved_hour"), f"{prefix}.shared_bus.first_unserved_hour")
    unserved = _number(shared.get("unserved_kwh"), f"{prefix}.shared_bus.unserved_kwh")
    served_fraction = _number(shared.get("served_fraction"), f"{prefix}.shared_bus.served_fraction")
    if served_fraction > 1.0:
        blockers.append(f"reserve_margin:{prefix}:served_fraction_out_of_range")
    if headroom > capacity:
        blockers.append(f"reserve_margin:{prefix}:headroom_exceeds_capacity")
    if minimum_end > capacity:
        blockers.append(f"reserve_margin:{prefix}:minimum_storage_exceeds_capacity")

    occupancy = _object(site.get("occupancy"), f"{prefix}.occupancy")
    service_loss = _object(occupancy.get("first_service_loss_hour"),
                           f"{prefix}.occupancy.first_service_loss_hour")
    for key in ("rejection", "scrubber", "treatment"):
        _optional_hour(service_loss.get(key), f"{prefix}.occupancy.first_service_loss_hour.{key}")
    for key in ("first_thermal_ceiling_crossing_hour", "first_thermal_floor_crossing_hour",
                "first_co2_ceiling_crossing_hour", "first_o2_floor_crossing_hour"):
        _optional_hour(occupancy.get(key), f"{prefix}.occupancy.{key}")

    autonomy = _object(site.get("autonomy"), f"{prefix}.autonomy")
    unmet = _object(autonomy.get("unmet"), f"{prefix}.autonomy.unmet")
    unmet_values = {
        key: _number(unmet.get(key), f"{prefix}.autonomy.unmet.{key}") for key in SUPPORT_RESOURCES
    }
    first_shortfall = _optional_hour(autonomy.get("first_shortfall_hour"),
                                     f"{prefix}.autonomy.first_shortfall_hour")

    shortfall_ratio = _number(site.get("shortfall_ratio"), f"{prefix}.shortfall_ratio")
    if shortfall_ratio > 1.0:
        blockers.append(f"reserve_margin:{prefix}:shortfall_ratio_out_of_range")
    expected_ratio = sum(1 for value in unmet_values.values() if value > 0.0) / len(SUPPORT_RESOURCES)
    if abs(shortfall_ratio - expected_ratio) > 1e-9:
        blockers.append(f"reserve_margin:{prefix}:shortfall_ratio_mismatch")

    if "power_coupled" in site and site["power_coupled"] is not None:
        _audit_power_coupled(site["power_coupled"], index, blockers)

    energy_constrained = unserved > 0.0 or first_shortfall is not None or shortfall_ratio > 0.0
    return {
        "scenario": scenario,
        "energy_constrained": energy_constrained,
        "unserved_kwh": unserved,
        "shortfall_ratio": shortfall_ratio,
        "served_fraction": served_fraction,
        "storage_headroom_at_worst_interval_kwh": headroom,
    }


def _resolve_profile_path(workspace, profile_artifact):
    raw = _text(profile_artifact, "shared_bus_profile.artifact")
    if "\\" in raw or "." in raw.split("/") or "." in PurePosixPath(raw).parts:
        raise TaskContractError("shared_bus_profile.artifact must be a clean relative POSIX path")
    normalized = PurePosixPath(raw)
    normalized_str = normalized.as_posix()
    profile_path = _safe_project_path(workspace, HABITAT_PROJECT, normalized_str,
                                      "shared_bus_profile")
    project_root = (Path(workspace).resolve() / HABITAT_PROJECT).resolve()
    current = project_root
    for part in normalized.parts:
        current = current / part
        if current.is_symlink():
            raise TaskContractError("shared_bus_profile.artifact cannot traverse a symlink")
    return normalized_str, profile_path


def audit_reserve_margin(document, workspace, profile_artifact=SHARED_BUS_PROFILE_ARTIFACT):
    """Audit one synthetic reserve-margin export; descriptive rehearsal eligibility only."""
    document = _object(document, "reserve-margin document")
    if document.get("schema") != SCHEMA:
        raise TaskContractError(f"schema must be {SCHEMA}")

    blockers = _scan_forbidden_flags(document)
    blockers.extend(_scan_claim_flags(document))
    if document.get("sustainability") != "not_assessed":
        blockers.append("reserve_margin:sustainability_must_be_not_assessed")
    if document.get("habitability_assessed") is not False:
        blockers.append("reserve_margin:habitability_assessed_must_be_false")
    if document.get("physical_operation_authorized") is not False:
        blockers.append("reserve_margin:physical_operation_authorized_must_be_false")
    if document.get("source_schema") != SOURCE_SCHEMA:
        blockers.append("reserve_margin:source_schema_mismatch")
    scope = _object(document.get("scope"), "scope")
    if scope.get("status") != SCOPE_STATUS:
        blockers.append("reserve_margin:scope_status_mismatch")
    note = scope.get("note")
    if not isinstance(note, str) or not note.strip():
        blockers.append("reserve_margin:scope_note_missing")

    days = _integer(document.get("days"), "days", minimum=1)
    duration_hours = _number(document.get("duration_hours"), "duration_hours")
    if duration_hours != days * 24:
        blockers.append("reserve_margin:duration_hours_mismatch")

    expected_profile = _text(document.get("shared_bus_profile_sha256"), "shared_bus_profile_sha256")
    if not SHA256_RE.fullmatch(expected_profile):
        raise TaskContractError("shared_bus_profile_sha256 must be a lowercase SHA-256")
    normalized_artifact, profile_path = _resolve_profile_path(workspace, profile_artifact)
    profile_pin = {
        "project": HABITAT_PROJECT,
        "artifact": normalized_artifact,
        "expected_sha256": expected_profile,
        "actual_sha256": None,
        "verified": False,
    }
    if not profile_path.is_file():
        blockers.append("reserve_margin:shared_bus_profile_missing")
    else:
        actual = hashlib.sha256(profile_path.read_bytes()).hexdigest()
        profile_pin["actual_sha256"] = actual
        if actual != expected_profile:
            blockers.append("reserve_margin:shared_bus_profile_digest_mismatch")
        else:
            profile_pin["verified"] = True

    raw_sites = _list(document.get("sites"), "sites")
    if not raw_sites:
        blockers.append("reserve_margin:sites_empty")
    sites_out = [_audit_site(raw_site, index, blockers)
                 for index, raw_site in enumerate(raw_sites)]

    deduped = list(dict.fromkeys(blockers))
    return {
        "schema": AUDIT_SCHEMA,
        "status": "eligible_for_rehearsal_bookkeeping" if not deduped else "blocked",
        "blockers": deduped,
        "days": days,
        "duration_hours": duration_hours,
        "shared_bus_profile_pin": profile_pin,
        "site_count": len(sites_out),
        "energy_constrained_site_count": sum(
            1 for site in sites_out if site["energy_constrained"]),
        "sites": sites_out,
        "sustainability": "not_assessed",
        "habitability_assessed": False,
        "physical_operation_authorized": False,
        "authorization": "not_granted_descriptive_bookkeeping_only",
    }
