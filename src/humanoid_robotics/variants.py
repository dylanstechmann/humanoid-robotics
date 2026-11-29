"""Audit comparative manual, fixed-arm, and humanoid inert-transfer variants."""

from __future__ import annotations

import csv
import hashlib
import io
import json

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

SCHEMA = "humanoid-robotics/variant-comparison-rehearsal/1"
AUDIT_SCHEMA = "humanoid-robotics/variant-audit/1"
SOURCE_SCHEMA = "pocket-pal-variant-comparison-concept/1"
EVIDENCE_KEYS = ("robot_profile", "variant_comparison", "course_schedule")
REQUIRED_VARIANTS = ("manual_fixture", "stationary_arm", "pocket_pal_humanoid")


def _pinned_evidence(document, workspace, keys):
    evidence = _object(document.get("evidence"), "evidence")
    loaded = {}
    pins = {}
    blockers = []
    for key in keys:
        field = f"evidence.{key}"
        reference = _object(evidence.get(key), field)
        project = _text(reference.get("project"), f"{field}.project")
        artifact = _text(reference.get("artifact"), f"{field}.artifact")
        expected = _text(reference.get("sha256"), f"{field}.sha256")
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
            blockers.append(f"evidence:{key}:missing")
            continue
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        pins[key]["actual_sha256"] = actual
        if actual != expected:
            blockers.append(f"evidence:{key}:digest_mismatch")
            continue
        pins[key]["verified"] = True
        loaded[key] = raw
    return loaded, pins, blockers


def _audit_variant_custody(variant, required_objects, variant_id):
    blockers = []
    prefix = f"variant:{variant_id}"

    if variant.get("concept_only") is not True:
        blockers.append(f"{prefix}:concept_scope_missing")
    readiness = variant.get("physical_readiness")
    if not isinstance(readiness, dict) or readiness.get("manufacturing_release") is not False:
        blockers.append(f"{prefix}:manufacturing_boundary_missing")

    evidence = _object(variant.get("evidence"), f"{prefix}.evidence")
    checked_poses = evidence.get("checked_poses")
    if isinstance(checked_poses, bool) or not isinstance(checked_poses, int):
        raise TaskContractError(f"{prefix}.evidence.checked_poses must be an integer")
    if checked_poses != 0:
        blockers.append(f"{prefix}:checked_poses_nonzero")
    if evidence.get("physics_validated") is not False:
        blockers.append(f"{prefix}:physics_validated_must_be_false")
    if evidence.get("measured_capability") is not False:
        blockers.append(f"{prefix}:measured_capability_must_be_false")

    assumptions = _object(variant.get("assumptions"), f"{prefix}.assumptions")
    if assumptions.get("synthetic_only") is not True:
        blockers.append(f"{prefix}:assumptions_must_be_synthetic_only")
    duration_min = _number(assumptions.get("assumed_duration_minutes"), f"{prefix}.assumed_duration_minutes", minimum=0)
    energy_kwh = _number(assumptions.get("assumed_energy_kwh"), f"{prefix}.assumed_energy_kwh", minimum=0)
    interventions = assumptions.get("required_supervisor_interventions")
    if isinstance(interventions, bool) or not isinstance(interventions, int) or interventions < 0:
        raise TaskContractError(f"{prefix}.required_supervisor_interventions must be a non-negative integer")

    footprint = _text(variant.get("workspace_footprint_class"), f"{prefix}.workspace_footprint_class")
    morphology = _text(variant.get("morphology"), f"{prefix}.morphology")
    label = _text(variant.get("label"), f"{prefix}.label")

    task = _object(variant.get("task"), f"{prefix}.task")
    task_objects = _list(task.get("objects"), f"{prefix}.task.objects")
    declared_names = [
        _text(_object(row, f"{prefix}.task.objects[{idx}]").get("name"), f"{prefix}.task.objects[{idx}].name")
        for idx, row in enumerate(task_objects)
    ]
    for obj_name in required_objects:
        if declared_names.count(obj_name) != 1:
            blockers.append(f"{prefix}:task_object_missing:{obj_name}")

    frames = _list(variant.get("frames"), f"{prefix}.frames")
    held = None
    acquired = {name: 0 for name in required_objects}
    released = {name: 0 for name in required_objects}
    review_after_all_releases = False

    for index, frame in enumerate(frames):
        frame = _object(frame, f"{prefix}.frames[{index}]")
        if frame.get("index") != index:
            raise TaskContractError(f"{prefix}: frame indices must be contiguous from zero")
        event = frame.get("event")
        frame_held = frame.get("held_object")
        if event == "grasp":
            if held is not None or not isinstance(frame_held, str) or not frame_held:
                blockers.append(f"{prefix}:invalid_grasp_state")
            held = frame_held
            if held in acquired:
                acquired[held] += 1
        elif event == "release":
            if held is None or frame_held is not None:
                blockers.append(f"{prefix}:invalid_release_state")
            if held in released:
                released[held] += 1
            held = None
        elif event == "human_review_required":
            if held is not None or frame_held is not None:
                blockers.append(f"{prefix}:review_while_holding_object")
            if all(acquired[name] == 1 and released[name] == 1 for name in required_objects):
                review_after_all_releases = True
        elif event is not None:
            raise TaskContractError(f"{prefix}.frames[{index}].event is not recognized")
        elif frame_held != held:
            blockers.append(f"{prefix}:held_object_state_mismatch")

    for obj_name in required_objects:
        if acquired[obj_name] != 1 or released[obj_name] != 1:
            blockers.append(f"{prefix}:single_acquire_release_required:{obj_name}")
    if held is not None:
        blockers.append(f"{prefix}:object_held_at_end")
    if not review_after_all_releases or not frames or frames[-1].get("event") != "human_review_required":
        blockers.append(f"{prefix}:final_human_review_required")

    record = {
        "variant_id": variant_id,
        "morphology": morphology,
        "label": label,
        "workspace_footprint_class": footprint,
        "checked_poses": checked_poses,
        "frame_count": len(frames),
        "assumed_duration_minutes": duration_min,
        "assumed_energy_kwh": energy_kwh,
        "required_supervisor_interventions": interventions,
        "custody_verified": not blockers,
        "custody_counts": {
            name: {"acquired": acquired[name], "released": released[name]}
            for name in required_objects
        },
        "final_human_review": bool(frames and frames[-1].get("event") == "human_review_required"),
        "blockers": blockers,
    }
    return record, blockers


def audit_variants(document, workspace):
    """Audit comparative manual, fixed-arm, and humanoid inert transfer variants."""
    document = _object(document, "variant contract")
    if document.get("schema") != SCHEMA:
        raise TaskContractError(f"schema must be {SCHEMA}")
    comparison_id = _text(document.get("comparison_id"), "comparison_id")
    if document.get("scope") != "simulation_only":
        raise TaskContractError("scope must be simulation_only")
    robot_id = _text(_object(document.get("robot"), "robot").get("id"), "robot.id")

    raw_objects = _list(document.get("objects"), "objects")
    if not raw_objects:
        raise TaskContractError("objects must contain at least one inert carrier")
    required_objects = []
    for index, obj in enumerate(raw_objects):
        obj = _object(obj, f"objects[{index}]")
        name = _text(obj.get("source_name"), f"objects[{index}].source_name")
        if obj.get("inert") is not True:
            raise TaskContractError(f"objects[{index}].inert must be true")
        if name in required_objects:
            raise TaskContractError(f"duplicate object source_name: {name}")
        required_objects.append(name)

    loaded, pins, blockers = _pinned_evidence(document, workspace, EVIDENCE_KEYS)
    variants_out = []
    comparison_summary = None
    course_context = None

    if len(loaded) == len(EVIDENCE_KEYS):
        profile = _json(loaded["robot_profile"], "robot profile")
        source = _json(loaded["variant_comparison"], "variant comparison")
        try:
            course_rows = list(csv.DictReader(io.StringIO(loaded["course_schedule"].decode("utf-8"))))
        except UnicodeDecodeError as error:
            raise TaskContractError(f"course schedule is not UTF-8: {error}") from error
        if not course_rows or "zone" not in course_rows[0]:
            raise TaskContractError("course schedule has no zone column")

        zones = sorted({row["zone"] for row in course_rows if row.get("zone")})
        course_context = {
            "row_count": len(course_rows),
            "zones": zones,
            "humanoid_concept_rows": sum(1 for row in course_rows if row.get("operator_class") == "humanoid-concept"),
            "human_rows": sum(1 for row in course_rows if row.get("operator_class") == "human"),
        }

        if profile.get("schema") != "humanoid-robotics/robot-profile/1":
            blockers.append("robot_profile:schema_mismatch")
        if profile.get("id") != robot_id:
            blockers.append("robot_profile:id_mismatch")
        if profile.get("stage") != "digital_concept":
            blockers.append("robot_profile:digital_concept_required")

        if source.get("schema") != SOURCE_SCHEMA:
            blockers.append("variant_comparison:schema_mismatch")
        if source.get("concept_only") is not True:
            blockers.append("variant_comparison:concept_scope_missing")
        readiness = source.get("physical_readiness")
        if (
            not isinstance(readiness, dict)
            or readiness.get("manufacturing_release") is not False
            or readiness.get("physical_operation_authorized") is not False
        ):
            blockers.append("variant_comparison:physical_boundary_missing")

        source_evidence = _object(source.get("evidence"), "variant_comparison.evidence")
        top_checked = source_evidence.get("checked_poses")
        if isinstance(top_checked, bool) or not isinstance(top_checked, int):
            raise TaskContractError("variant_comparison.evidence.checked_poses must be an integer")
        if top_checked != 0:
            blockers.append("variant_comparison:checked_poses_nonzero")
        if source_evidence.get("physics_validated") is not False:
            blockers.append("variant_comparison:physics_validated_must_be_false")
        if source_evidence.get("measured_capability") is not False:
            blockers.append("variant_comparison:measured_capability_must_be_false")
        if source_evidence.get("hardware_tested") is not False:
            blockers.append("variant_comparison:hardware_tested_must_be_false")

        shared_task = _object(source.get("shared_task"), "variant_comparison.shared_task")
        shared_objects = _list(shared_task.get("objects"), "variant_comparison.shared_task.objects")
        shared_map = {}
        for idx, item in enumerate(shared_objects):
            item = _object(item, f"shared_task.objects[{idx}]")
            name = _text(item.get("name"), f"shared_task.objects[{idx}].name")
            shared_map[name] = item.get("inert") is True
        for name in required_objects:
            if name not in shared_map:
                blockers.append(f"variant_comparison:shared_object_missing:{name}")
            elif not shared_map[name]:
                blockers.append(f"variant_comparison:shared_object_not_inert:{name}")

        raw_variants = _list(source.get("variants"), "variant_comparison.variants")
        seen_ids = set()
        for idx, variant in enumerate(raw_variants):
            variant = _object(variant, f"variant_comparison.variants[{idx}]")
            variant_id = _text(variant.get("variant_id"), f"variant_comparison.variants[{idx}].variant_id")
            if variant_id in seen_ids:
                raise TaskContractError(f"duplicate variant_id: {variant_id}")
            seen_ids.add(variant_id)
            record, v_blockers = _audit_variant_custody(variant, required_objects, variant_id)
            variants_out.append(record)
            blockers.extend(v_blockers)

        for required_id in REQUIRED_VARIANTS:
            if required_id not in seen_ids:
                blockers.append(f"variant_comparison:missing_required_variant:{required_id}")

        if variants_out:
            by_duration = min(variants_out, key=lambda v: (v["assumed_duration_minutes"], v["variant_id"]))
            by_energy = min(variants_out, key=lambda v: (v["assumed_energy_kwh"], v["variant_id"]))
            by_interventions = min(variants_out, key=lambda v: (v["required_supervisor_interventions"], v["variant_id"]))
            humanoid_row = next((v for v in variants_out if v["variant_id"] == "pocket_pal_humanoid"), None)
            manual_row = next((v for v in variants_out if v["variant_id"] == "manual_fixture"), None)
            comparison_summary = {
                "variant_count": len(variants_out),
                "all_checked_poses_zero": all(v["checked_poses"] == 0 for v in variants_out),
                "all_custody_verified": all(v["custody_verified"] for v in variants_out),
                "lowest_assumed_duration_variant": by_duration["variant_id"],
                "lowest_assumed_energy_variant": by_energy["variant_id"],
                "lowest_supervisor_interventions_variant": by_interventions["variant_id"],
                "humanoid_vs_manual_duration_ratio": (
                    round(humanoid_row["assumed_duration_minutes"] / manual_row["assumed_duration_minutes"], 6)
                    if humanoid_row and manual_row and manual_row["assumed_duration_minutes"] > 0
                    else None
                ),
                "humanoid_vs_manual_energy_delta_kwh": (
                    round(humanoid_row["assumed_energy_kwh"] - manual_row["assumed_energy_kwh"], 6)
                    if humanoid_row and manual_row
                    else None
                ),
                "footprint_classes": {v["variant_id"]: v["workspace_footprint_class"] for v in variants_out},
                "note": "All duration, energy, and intervention figures are synthetic concept assumptions with checked_poses == 0; not measured performance.",
            }

    return {
        "schema": AUDIT_SCHEMA,
        "comparison_id": comparison_id,
        "robot_id": robot_id,
        "scope": "simulation_only",
        "required_objects": required_objects,
        "status": "eligible_for_simulated_comparison" if not blockers else "blocked",
        "blockers": blockers,
        "evidence": pins,
        "course_workspace_context": course_context,
        "variants": variants_out,
        "comparison_summary": comparison_summary,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
    }
