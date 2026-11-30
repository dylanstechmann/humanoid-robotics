"""Audit a symbolic inert-transfer sweep report against pinned CAD workspace fixtures."""

from __future__ import annotations

import hashlib

from .custody import _scan_forbidden_flags
from .task import (
    SHA256_RE,
    TaskContractError,
    _json,
    _list,
    _number,
    _object,
    _safe_project_path,
    _text,
)

CONTRACT_SCHEMA = "humanoid-robotics/sweep-audit-contract/1"
REPORT_SCHEMA = "pocket-pal-inert-transfer-sweep/1"
AUDIT_SCHEMA = "humanoid-robotics/sweep-audit/1"
CAD_PROJECT = "machine-cad-agent"
EVIDENCE_KEY = "inert_transfer_sweep"
REQUIRED_VARIANTS = ("manual_fixture", "stationary_arm", "pocket_pal_humanoid")
PIN_KEYS = ("sweep_fixture", "variant_comparison_fixture")
GAIN_FIELDS = (
    "duration_mass_gain",
    "duration_reach_gain",
    "energy_mass_gain",
    "energy_reach_gain",
)


def _grid_values(value, field):
    values = _list(value, field)
    if not values:
        raise TaskContractError(f"{field} must be a non-empty list")
    parsed = [_number(item, f"{field}[{index}]", minimum=0.000001)
              for index, item in enumerate(values)]
    for previous, current in zip(parsed, parsed[1:]):
        if current <= previous:
            raise TaskContractError(f"{field} must be strictly ascending")
    return parsed


def _integer(value, field, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TaskContractError(f"{field} must be an integer")
    if value < minimum:
        raise TaskContractError(f"{field} must be at least {minimum}")
    return value


def _finite(value, field, *, minimum=0.0):
    return _number(value, field, minimum=minimum)


def _pinned_report(contract, workspace):
    evidence = _object(contract.get("evidence"), "evidence")
    reference = _object(evidence.get(EVIDENCE_KEY), f"evidence.{EVIDENCE_KEY}")
    project = _text(reference.get("project"), f"evidence.{EVIDENCE_KEY}.project")
    artifact = _text(reference.get("artifact"), f"evidence.{EVIDENCE_KEY}.artifact")
    expected = _text(reference.get("sha256"), f"evidence.{EVIDENCE_KEY}.sha256")
    if not SHA256_RE.fullmatch(expected):
        raise TaskContractError(f"evidence.{EVIDENCE_KEY}.sha256 must be a lowercase SHA-256")
    path = _safe_project_path(workspace, project, artifact, f"evidence.{EVIDENCE_KEY}")
    pin = {
        "project": project,
        "artifact": artifact,
        "expected_sha256": expected,
        "actual_sha256": None,
        "verified": False,
    }
    blockers = []
    raw = None
    if not path.is_file():
        blockers.append(f"evidence:{EVIDENCE_KEY}:missing")
        return pin, None, blockers
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    pin["actual_sha256"] = actual
    if actual != expected:
        blockers.append(f"evidence:{EVIDENCE_KEY}:digest_mismatch")
        return pin, None, blockers
    pin["verified"] = True
    return pin, raw, blockers


def _audit_grid(report, blockers):
    grid_doc = _object(report.get("grid"), "sweep report grid")
    payloads = _grid_values(grid_doc.get("payload_kg"), "sweep report grid.payload_kg")
    reaches = _grid_values(grid_doc.get("reach_m"), "sweep report grid.reach_m")
    grid_cells = _integer(grid_doc.get("grid_cells"), "sweep report grid.grid_cells", minimum=1)
    if grid_cells != len(payloads) * len(reaches):
        blockers.append("sweep_report:grid_cell_count_mismatch")
    return payloads, reaches, grid_cells


def _audit_variants(report, payloads, reaches, cells, blockers):
    variants = _list(report.get("variants"), "sweep report variants")
    variant_ids = [
        _text(_object(row, f"sweep report variants[{index}]").get("variant_id"),
              f"sweep report variants[{index}].variant_id")
        for index, row in enumerate(variants)
    ]
    if tuple(variant_ids) != REQUIRED_VARIANTS:
        blockers.append("sweep_report:variant_ids_mismatch")

    per_variant_cells = len(payloads) * len(reaches)
    offset = 0
    variants_out = []
    for index, raw_variant in enumerate(variants):
        variant = _object(raw_variant, f"sweep report variants[{index}]")
        variant_id = variant_ids[index]
        if set(variant) != {
            "variant_id", "morphology", "baseline_duration_minutes", "baseline_energy_kwh",
            *GAIN_FIELDS, "cell_count", "symbolic_duration_minutes", "symbolic_energy_kwh",
        }:
            blockers.append(f"sweep_report:variants[{index}]:keys_mismatch")
        _finite(variant.get("baseline_duration_minutes"),
                f"sweep report variants[{index}].baseline_duration_minutes")
        _finite(variant.get("baseline_energy_kwh"),
                f"sweep report variants[{index}].baseline_energy_kwh")
        for field in GAIN_FIELDS:
            gain = _finite(variant.get(field), f"sweep report variants[{index}].{field}")
            if gain > 1.0:
                blockers.append(f"sweep_report:variants[{index}]:{field}_out_of_range")
        cell_count = _integer(variant.get("cell_count"),
                              f"sweep report variants[{index}].cell_count", minimum=1)
        if cell_count != per_variant_cells:
            blockers.append(f"sweep_report:variants[{index}]:cell_count_mismatch")

        window = cells[offset:offset + per_variant_cells]
        offset += per_variant_cells
        durations = []
        energies = []
        for position, raw_cell in enumerate(window):
            cell = _object(raw_cell, f"sweep report cells[{offset - per_variant_cells + position}]")
            if cell.get("variant_id") != variant_id:
                blockers.append(f"sweep_report:variants[{index}]:cell_variant_mismatch")
            expected_payload = payloads[position // len(reaches)]
            expected_reach = reaches[position % len(reaches)]
            if cell.get("payload_kg") != expected_payload or cell.get("reach_m") != expected_reach:
                blockers.append(f"sweep_report:variants[{index}]:cell_grid_mismatch")
            durations.append(_finite(cell.get("symbolic_duration_minutes"),
                                     f"sweep report cells[{position}].symbolic_duration_minutes"))
            energies.append(_finite(cell.get("symbolic_energy_kwh"),
                                    f"sweep report cells[{position}].symbolic_energy_kwh"))

        declared_duration = _object(variant.get("symbolic_duration_minutes"),
                                    f"sweep report variants[{index}].symbolic_duration_minutes")
        declared_energy = _object(variant.get("symbolic_energy_kwh"),
                                  f"sweep report variants[{index}].symbolic_energy_kwh")
        arithmetic_verified = True
        if durations:
            if (declared_duration.get("min") != min(durations)
                    or declared_duration.get("max") != max(durations)):
                blockers.append(f"sweep_report:variants[{index}]:duration_min_max_mismatch")
                arithmetic_verified = False
            if (declared_energy.get("min") != min(energies)
                    or declared_energy.get("max") != max(energies)):
                blockers.append(f"sweep_report:variants[{index}]:energy_min_max_mismatch")
                arithmetic_verified = False
        variants_out.append({
            "variant_id": variant_id,
            "morphology": variant.get("morphology"),
            "cell_count": cell_count,
            "symbolic_duration_minutes": {
                "min": min(durations) if durations else None,
                "max": max(durations) if durations else None,
            },
            "symbolic_energy_kwh": {
                "min": min(energies) if energies else None,
                "max": max(energies) if energies else None,
            },
            "arithmetic_verified": arithmetic_verified,
        })
    if offset != len(cells):
        blockers.append("sweep_report:cells_unconsumed")
    return variants_out


def _audit_source_pins(report, workspace, blockers):
    source = _object(report.get("source_pins"), "sweep report source_pins")
    pins_out = {}
    for key in PIN_KEYS:
        entry = _object(source.get(key), f"sweep report source_pins.{key}")
        artifact = _text(entry.get("artifact"), f"sweep report source_pins.{key}.artifact")
        digest = _text(entry.get("sha256"), f"sweep report source_pins.{key}.sha256")
        if not SHA256_RE.fullmatch(digest):
            raise TaskContractError(f"sweep report source_pins.{key}.sha256 must be a lowercase SHA-256")
        pin = {
            "project": CAD_PROJECT,
            "artifact": artifact,
            "expected_sha256": digest,
            "actual_sha256": None,
            "verified": False,
        }
        path = _safe_project_path(workspace, CAD_PROJECT, artifact, f"source_pins.{key}")
        if not path.is_file():
            blockers.append(f"sweep_report:source_pin_missing:{key}")
            pins_out[key] = pin
            continue
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        pin["actual_sha256"] = actual
        if actual != digest:
            blockers.append(f"sweep_report:source_pin_digest_mismatch:{key}")
        else:
            pin["verified"] = True
        declared_bytes = entry.get("bytes")
        if declared_bytes is not None and declared_bytes != len(raw):
            blockers.append(f"sweep_report:source_pin_bytes_mismatch:{key}")
        if "expected_sha256" in entry:
            if entry["expected_sha256"] != digest or entry.get("pin_verified") is not True:
                blockers.append(f"sweep_report:source_pin_self_check_failed:{key}")
        pins_out[key] = pin
    return pins_out


def audit_sweep(contract, workspace):
    """Audit one symbolic inert-transfer sweep report against pinned workspace fixtures."""
    contract = _object(contract, "sweep contract")
    if contract.get("schema") != CONTRACT_SCHEMA:
        raise TaskContractError(f"schema must be {CONTRACT_SCHEMA}")
    sweep_id = _text(contract.get("sweep_id"), "sweep_id")
    if contract.get("scope") != "simulation_only":
        raise TaskContractError("scope must be simulation_only")

    report_pin, raw, blockers = _pinned_report(contract, workspace)
    grid_out = None
    variant_count = 0
    row_count = 0
    variants_out = []
    pins_out = {}

    if raw is not None:
        report = _json(raw, "inert transfer sweep report")
        blockers.extend(_scan_forbidden_flags(report))
        if report.get("schema") != REPORT_SCHEMA:
            blockers.append("sweep_report:schema_mismatch")
        if report.get("concept_only") is not True:
            blockers.append("sweep_report:concept_only_must_be_true")
        if report.get("symbolic_model_only") is not True:
            blockers.append("sweep_report:symbolic_model_only_must_be_true")
        checked_poses = report.get("checked_poses")
        if isinstance(checked_poses, bool) or not isinstance(checked_poses, int):
            raise TaskContractError("sweep report checked_poses must be an integer")
        if checked_poses != 0:
            blockers.append("sweep_report:checked_poses_nonzero")
        if report.get("physics_validated") is not False:
            blockers.append("sweep_report:physics_validated_must_be_false")
        if report.get("measured_capability") is not False:
            blockers.append("sweep_report:measured_capability_must_be_false")
        if report.get("manufacturing_release") is not False:
            blockers.append("sweep_report:manufacturing_release_must_be_false")
        if report.get("physical_operation_authorized") is not False:
            blockers.append("sweep_report:physical_operation_authorized_must_be_false")

        payloads, reaches, grid_cells = _audit_grid(report, blockers)
        grid_out = {
            "payload_kg": payloads,
            "reach_m": reaches,
            "grid_cells": grid_cells,
        }
        cells = _list(report.get("cells"), "sweep report cells")
        raw_variants = _list(report.get("variants"), "sweep report variants")
        variant_count = len(raw_variants)
        row_count = _integer(report.get("row_count"), "sweep report row_count")
        if row_count != len(cells):
            blockers.append("sweep_report:row_count_mismatch")
        expected_rows = grid_cells * variant_count
        if len(cells) != expected_rows:
            blockers.append("sweep_report:rows_vs_grid_mismatch")
        variants_out = _audit_variants(report, payloads, reaches, cells, blockers)
        pins_out = _audit_source_pins(report, workspace, blockers)

    deduped = list(dict.fromkeys(blockers))
    return {
        "schema": AUDIT_SCHEMA,
        "sweep_id": sweep_id,
        "scope": "simulation_only",
        "report_pin": report_pin,
        "status": "eligible_for_symbolic_comparison" if not deduped else "blocked",
        "blockers": deduped,
        "grid": grid_out,
        "variant_count": variant_count,
        "row_count": row_count,
        "variants": variants_out,
        "source_pins": pins_out,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
    }
