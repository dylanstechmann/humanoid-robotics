"""Track Stage 0-4 fabrication and subsystem qualification gates for a humanoid concept."""

from __future__ import annotations

import csv
import hashlib
import io

from .task import (
    SHA256_RE,
    TaskContractError,
    _json,
    _list,
    _object,
    _safe_project_path,
    _text,
)

SCHEMA = "humanoid-robotics/readiness-check/1"
AUDIT_SCHEMA = "humanoid-robotics/readiness-audit/1"
EVIDENCE_KEYS = (
    "robot_profile",
    "pocket_pal_config",
    "hardware_reference",
    "bunker_quality_gates",
)

HARDWARE_TRACKED_GROUPS = ("blender", "powder")
NON_OWNER_REFERENCE_FIELDS = {
    "blender": {
        "outer_diameter_mm": "advertised_listing_unmeasured",
        "overall_height_mm": "advertised_listing_unmeasured",
    },
    "powder": {
        "manufacturer_serving_scoops": "manufacturer_reference_unmeasured",
        "manufacturer_serving_mass_g": "manufacturer_reference_unmeasured",
        "net_content_mass_g": "manufacturer_reference_unmeasured",
    },
}


def _verify_pins(document, workspace, keys):
    evidence = _object(document.get("evidence"), "evidence")
    loaded = {}
    pins = {}
    pin_blockers = []
    for key in keys:
        field = f"evidence.{key}"
        ref = _object(evidence.get(key), field)
        project = _text(ref.get("project"), f"{field}.project")
        artifact = _text(ref.get("artifact"), f"{field}.artifact")
        expected = _text(ref.get("sha256"), f"{field}.sha256")
        if not SHA256_RE.fullmatch(expected):
            raise TaskContractError(f"{field}.sha256 must be a lowercase SHA-256")
        path = _safe_project_path(workspace, project, artifact, field)
        pins[key] = {
            "project": project,
            "artifact": artifact,
            "expected_sha256": expected,
            "actual_sha256": None,
            "verified": False,
        }
        if not path.is_file():
            pin_blockers.append(f"evidence:{key}:missing")
            continue
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        pins[key]["actual_sha256"] = actual
        if actual != expected:
            pin_blockers.append(f"evidence:{key}:digest_mismatch")
            continue
        pins[key]["verified"] = True
        loaded[key] = raw
    return loaded, pins, pin_blockers


def _inspect_hardware_reference(hw_ref):
    ref_status = str(hw_ref.get("status", "reference_only_unmeasured"))
    missing_fields = []
    reference_only_fields = []
    measured_fields = []
    groups = {}

    for group_name in HARDWARE_TRACKED_GROUPS:
        group = _object(hw_ref.get(group_name), f"hardware_reference.{group_name}")
        group_missing = []
        group_ref = []
        group_measured = []
        non_owner = NON_OWNER_REFERENCE_FIELDS.get(group_name, {})
        for field_name, value in group.items():
            full_name = f"{group_name}.{field_name}"
            if value is None:
                group_missing.append(field_name)
                missing_fields.append(full_name)
            elif field_name in non_owner:
                group_ref.append(field_name)
                reference_only_fields.append(full_name)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if ref_status == "reference_only_unmeasured":
                    group_ref.append(field_name)
                    reference_only_fields.append(full_name)
                else:
                    group_measured.append(field_name)
                    measured_fields.append(full_name)
        groups[group_name] = {
            "missing_count": len(group_missing),
            "reference_only_count": len(group_ref),
            "measured_count": len(group_measured),
            "missing_fields": group_missing,
            "reference_only_fields": group_ref,
            "measured_fields": group_measured,
        }

    return {
        "profile_id": hw_ref.get("profile_id"),
        "status": ref_status,
        "manufacturing_release": hw_ref.get("manufacturing_release"),
        "owner_variant_confirmed": bool(_object(hw_ref.get("powder"), "hardware_reference.powder").get("owner_variant_confirmed", False)),
        "missing_measurement_count": len(missing_fields),
        "reference_only_count": len(reference_only_fields),
        "measured_count": len(measured_fields),
        "missing_fields": missing_fields,
        "reference_only_fields": reference_only_fields,
        "measured_fields": measured_fields,
        "declared_missing_measurements": list(_list(hw_ref.get("missing_measurements", []), "hardware_reference.missing_measurements")),
        "groups": groups,
    }


def _parse_quality_gates(raw):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise TaskContractError(f"bunker_quality_gates is not UTF-8: {error}") from error
    reader = csv.DictReader(io.StringIO(text))
    columns = reader.fieldnames or []
    for required in ("gateId", "name", "relatedWorkPackages", "acceptanceAuthority", "status"):
        if required not in columns:
            raise TaskContractError(f"bunker_quality_gates missing column: {required}")
    gates = []
    for row in reader:
        gid = row["gateId"].strip()
        if not gid:
            raise TaskContractError("bunker_quality_gates contains empty gateId")
        gates.append({
            "gate_id": gid,
            "name": row["name"].strip(),
            "related_work_packages": row["relatedWorkPackages"].strip(),
            "acceptance_authority": row["acceptanceAuthority"].strip(),
            "status": row["status"].strip(),
        })
    return gates


def audit_readiness(document, workspace):
    """Audit Stage 0-4 readiness gates and enumerate every fabrication & site blocker."""
    document = _object(document, "readiness check")
    if document.get("schema") != SCHEMA:
        raise TaskContractError(f"schema must be {SCHEMA}")
    check_id = _text(document.get("check_id"), "check_id")
    if document.get("scope") != "simulation_only":
        raise TaskContractError("scope must be simulation_only")
    robot_id = _text(_object(document.get("robot"), "robot").get("id"), "robot.id")

    loaded, pins, pin_blockers = _verify_pins(document, workspace, EVIDENCE_KEYS)
    integrity_blockers = list(pin_blockers)
    fabrication_blockers = []
    stage_gates = {}
    hardware_summary = None
    nominal_cad = None
    site_gates_summary = None

    if len(loaded) == len(EVIDENCE_KEYS):
        profile = _json(loaded["robot_profile"], "robot_profile")
        cad_cfg = _json(loaded["pocket_pal_config"], "pocket_pal_config")
        hw_ref = _json(loaded["hardware_reference"], "hardware_reference")
        quality_gates = _parse_quality_gates(loaded["bunker_quality_gates"])

        if profile.get("schema") != "humanoid-robotics/robot-profile/1":
            integrity_blockers.append("robot_profile:schema_mismatch")
        if profile.get("id") != robot_id:
            integrity_blockers.append("robot_profile:id_mismatch")
        if profile.get("stage") != "digital_concept":
            integrity_blockers.append("robot_profile:digital_concept_required")
        if hw_ref.get("manufacturing_release") is not False:
            integrity_blockers.append("hardware_reference:manufacturing_release_must_be_false")

        profile_evidence = _object(profile.get("evidence"), "robot_profile.evidence")
        hardware_summary = _inspect_hardware_reference(hw_ref)

        nominal_cad = {
            "source_project": profile.get("source_project"),
            "source_config": profile.get("source_config"),
            "parameter_count": len(cad_cfg),
            "body_width_mm": cad_cfg.get("body_width_mm"),
            "body_height_mm": cad_cfg.get("body_height_mm"),
            "shoulder_span_mm": cad_cfg.get("shoulder_span_mm"),
            "gripper_max_opening_mm": cad_cfg.get("gripper_max_opening_mm"),
            "provenance": "nominal_cad_design_inputs_not_measured_hardware",
        }

        # Itemize every missing robot-profile evidence item.
        for ev_key, ev_status in profile_evidence.items():
            if ev_status != "verified":
                fabrication_blockers.append({
                    "id": f"PROFILE-{ev_key.upper()}",
                    "gate": (
                        "whole_body_simulation"
                        if ev_key in ("whole_body_simulation", "balance_and_contact")
                        else "protective_functions_and_stopping"
                        if ev_key in ("measured_stopping", "protective_functions")
                        else "fabrication_release"
                    ),
                    "category": "robot_profile_evidence",
                    "item": ev_key,
                    "status": ev_status,
                    "reason": f"robots/pocket-pal/profile.json records evidence.{ev_key} as {ev_status!r}.",
                })

        # Itemize missing hardware_reference null measurements.
        for field_path in hardware_summary["missing_fields"]:
            fabrication_blockers.append({
                "id": f"HW-NULL-{field_path.upper().replace('.', '-')}",
                "gate": "subsystem_evidence",
                "category": "missing_hardware_measurement",
                "item": field_path,
                "status": "missing_null",
                "reason": f"machine-cad-agent/configs/hardware_reference.json has null for {field_path} (unmeasured).",
            })

        # Itemize core Stage 2-3 subsystem engineering absences.
        stage23_gaps = (
            ("SUBSYS-ACTUATOR", "subsystem_evidence", "actuator_torque_thermal_backlash", "No selected actuator bench torque, thermal, current, or backlash evidence."),
            ("SUBSYS-SENSOR-COMPUTE-POWER", "subsystem_evidence", "sensor_compute_power_comms", "No reviewed sensor, compute, power, or communications qualification records."),
            ("SUBSYS-STRUCTURAL-FEA", "fabrication_release", "structural_fea_and_fasteners", "No structural FEA, tolerance stackup, bearing, or fastener qualification."),
            ("SUBSYS-DRAWINGS-BOM-REVIEW", "fabrication_release", "versioned_drawings_bom_review", "No versioned fabrication drawings, released BOM, assembly records, or independent review."),
        )
        for bid, gate_name, item_name, reason in stage23_gaps:
            fabrication_blockers.append({
                "id": bid,
                "gate": gate_name,
                "category": "subsystem_qualification_gap",
                "item": item_name,
                "status": "missing",
                "reason": reason,
            })

        # Itemize every unresolved BUNKER-01 BG-001..BG-015 quality gate.
        unresolved_gates = [g for g in quality_gates if g["status"] == "UNRESOLVED"]
        for gate in unresolved_gates:
            fabrication_blockers.append({
                "id": f"OCE-{gate['gate_id']}",
                "gate": "site_construction_gates",
                "category": "unresolved_site_construction_gate",
                "item": gate["gate_id"],
                "status": gate["status"],
                "reason": f"BUNKER-01 quality gate {gate['gate_id']} ({gate['name']}) remains UNRESOLVED; authority: {gate['acceptance_authority']}.",
            })

        site_gates_summary = {
            "total_gates": len(quality_gates),
            "unresolved_count": len(unresolved_gates),
            "unresolved_gate_ids": [g["gate_id"] for g in unresolved_gates],
            "gates": quality_gates,
        }

        def _gate_blockers(gate_name):
            return [b["id"] for b in fabrication_blockers if b["gate"] == gate_name]

        stage_gates = {
            "portfolio_contract": {
                "stage": "Stage 0",
                "status": "passed_simulation_contract" if not integrity_blockers else "blocked",
                "blocker_count": len(integrity_blockers),
                "blockers": integrity_blockers,
            },
            "whole_body_simulation": {
                "stage": "Stage 1",
                "status": "blocked",
                "blocker_count": len(_gate_blockers("whole_body_simulation")),
                "blockers": _gate_blockers("whole_body_simulation"),
            },
            "subsystem_evidence": {
                "stage": "Stage 2",
                "status": "blocked",
                "blocker_count": len(_gate_blockers("subsystem_evidence")),
                "blockers": _gate_blockers("subsystem_evidence"),
            },
            "protective_functions_and_stopping": {
                "stage": "Stage 2-3",
                "status": "blocked",
                "blocker_count": len(_gate_blockers("protective_functions_and_stopping")),
                "blockers": _gate_blockers("protective_functions_and_stopping"),
            },
            "fabrication_release": {
                "stage": "Stage 3",
                "status": "blocked",
                "blocker_count": len(_gate_blockers("fabrication_release")),
                "blockers": _gate_blockers("fabrication_release"),
            },
            "site_construction_gates": {
                "stage": "Stage 3-4",
                "status": "blocked",
                "blocker_count": len(_gate_blockers("site_construction_gates")),
                "blockers": _gate_blockers("site_construction_gates"),
            },
        }

    sim_eligible = not integrity_blockers and len(loaded) == len(EVIDENCE_KEYS)

    return {
        "schema": AUDIT_SCHEMA,
        "check_id": check_id,
        "robot_id": robot_id,
        "scope": "simulation_only",
        "status": "simulation_rehearsal_only_fabrication_blocked" if sim_eligible else "blocked",
        "eligible_for_simulation_rehearsal": sim_eligible,
        "eligible_for_fabrication": False,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
        "integrity_blockers": integrity_blockers,
        "evidence": pins,
        "nominal_cad_envelope": nominal_cad,
        "hardware_reference_measurements": hardware_summary,
        "site_construction_gates": site_gates_summary,
        "stage_gates": stage_gates,
        "blocker_count": len(fabrication_blockers),
        "blockers": fabrication_blockers,
    }
