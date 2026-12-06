"""Audit the cross-portfolio robot-operations task registry as simulation-only bookkeeping.

The registry maps concept platforms (Pocket Pal and the BF-001 yard concept) to
construction work-package roles, farm yard tasks, habitat maintenance concepts and
inert lab-bench custody receipt types. The audit re-hashes every pinned sibling file
by explicit project/artifact path and fails closed on a missing file or digest
mismatch; link-only references are never read. Construction rows are cross-checked
against the BUNKER-01 robot-interface register and work-breakdown register, farm
rows against the role classes of the rural Florida yard schedule, and lab rows
against the receipt types accepted by ``audit-custody``. Every row must keep
``simulation_only`` true, ``physical_operation_authorized`` false,
``manufacturing_release`` false, ``human_review_required`` true and
``gates_unresolved`` true. The registry is standalone and adds no rows to the
interface manifests.
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

from .custody import SUPPORTED_RECEIPT_SCHEMAS, _scan_forbidden_flags
from .strict_json import loads_strict
from .task import (
    SHA256_RE,
    TaskContractError,
    _list,
    _object,
    _safe_project_path,
    _text,
)

SCHEMA = "humanoid-robotics/robot-operations-registry/1"
AUDIT_SCHEMA = "humanoid-robotics/robot-operations-audit/1"
DOMAINS = ("construction", "farm", "habitat_maintenance", "lab_bench_receipt")
REFERENCE_ROLES = (
    "platform_profile",
    "construction_register",
    "construction_work_breakdown",
    "farm_yard_schedule",
    "habitat_maintenance_module",
)
LINK_ONLY_ROLE = "habitat_maintenance_module"
PLATFORM_CLASSES = ("humanoid_concept", "farm_yard_equipment_concept")
ROLE_CLASS_PLATFORM_CLASSES = {
    "humanoid-concept": "humanoid_concept",
    "tracked-concept": "farm_yard_equipment_concept",
}
REQUIRED_CONSTRUCTION_RECORDS = ("RI-015", "RI-019", "RI-020")
HABITAT_MAINTENANCE_CONCEPTS = ("rejection", "scrubber", "treatment")
REQUIRED_LAB_RECEIPT_TYPES = (
    "bioprinting-workbench/inert-custody-receipt/1",
    "bioprinting-workbench/custody-chain/1",
    "organoid-size-interval-handoff/1",
    "baseevidence-desk-receipt/1",
    "iris-color-without-contacts/desk-receipt/1",
)
LAB_RECEIPT_TYPE_ALIASES = {
    "base-editing-hub/desk-receipt/2": "baseevidence-desk-receipt/1",
    "reversible-iris-color-change/desk-receipt/2": "iris-color-without-contacts/desk-receipt/1",
}
REFERENCE_KEYS = frozenset(
    ("reference_id", "project", "artifact", "reference_role", "sha256", "link_only")
)
PLATFORM_KEYS = frozenset(("platform_id", "platform_class", "source_reference_ids"))
OPERATION_KEYS = frozenset(
    (
        "operation_id",
        "domain",
        "platform_id",
        "role_class",
        "task_kind",
        "source_reference_ids",
        "source_record_ids",
        "work_package_ids",
        "receipt_type",
        "simulation_only",
        "physical_operation_authorized",
        "manufacturing_release",
        "human_review_required",
        "gates_unresolved",
    )
)
REQUIRED_TRUE_FLAGS = ("simulation_only", "human_review_required", "gates_unresolved")
REQUIRED_FALSE_FLAGS = ("physical_operation_authorized", "manufacturing_release")
NOTICE = (
    "Synthetic concept-task registry audit only; every operation stays simulation-only "
    "and authorizes no physical operation, fabrication, gate resolution or "
    "biological/clinical claim."
)


def _parse_json(raw, field):
    return _object(loads_strict(raw, field, TaskContractError), field)


def _parse_csv(raw, field, required_columns):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise TaskContractError(f"{field} is not UTF-8: {error}") from error
    reader = csv.DictReader(io.StringIO(text))
    columns = reader.fieldnames or []
    missing = sorted(set(required_columns) - set(columns))
    if missing:
        raise TaskContractError(f"{field} missing columns: {', '.join(missing)}")
    return list(reader)


def _register_index(raw, field):
    rows = _parse_csv(
        raw,
        field,
        ("task_id", "work_package", "role_class", "autonomy_class", "evidence_status", "human_gate"),
    )
    index = {}
    for row in rows:
        task_id = (row.get("task_id") or "").strip()
        if not task_id:
            raise TaskContractError(f"{field} contains an empty task_id")
        index[task_id] = row
    return index


def _work_breakdown_ids(raw, field):
    rows = _parse_csv(raw, field, ("id", "name"))
    ids = set()
    for row in rows:
        work_package_id = (row.get("id") or "").strip()
        if not work_package_id:
            raise TaskContractError(f"{field} contains an empty id")
        ids.add(work_package_id)
    return ids


def _farm_task_index(raw, field):
    document = _parse_json(raw, field)
    if document.get("schema") != "synthetic-farm-yard-tasks/1":
        raise TaskContractError(f"{field} schema must be synthetic-farm-yard-tasks/1")
    tasks = {}
    for index, row in enumerate(_list(document.get("tasks"), f"{field}.tasks")):
        row = _object(row, f"{field}.tasks[{index}]")
        task_id = _text(row.get("task_id"), f"{field}.tasks[{index}].task_id")
        tasks[task_id] = row
    return tasks


def _referenced(reference_ids, references, role):
    return [
        reference_id
        for reference_id in reference_ids
        if reference_id in references and references[reference_id]["reference_role"] == role
    ]


def audit_robot_operations(document, workspace):
    """Return a deterministic report over the pinned robot-operations registry."""
    document = _object(document, "robot-operations registry")
    if document.get("schema") != SCHEMA:
        raise TaskContractError(f"schema must be {SCHEMA}")
    registry_id = _text(document.get("registry_id"), "registry_id")
    if document.get("scope") != "simulation_only":
        raise TaskContractError("scope must be simulation_only")
    workspace = Path(workspace).resolve()

    blockers = list(_scan_forbidden_flags(document))

    references = {}
    pinned_raw = {}
    for index, row in enumerate(_list(document.get("references"), "references")):
        row = _object(row, f"references[{index}]")
        if set(row) != REFERENCE_KEYS:
            missing = sorted(REFERENCE_KEYS - set(row))
            extra = sorted(set(row) - REFERENCE_KEYS)
            detail = []
            if missing:
                detail.append("missing " + ",".join(missing))
            if extra:
                detail.append("unexpected " + ",".join(extra))
            raise TaskContractError(f"references[{index}] keys invalid: {'; '.join(detail)}")
        reference_id = _text(row.get("reference_id"), f"references[{index}].reference_id")
        if reference_id in references:
            raise TaskContractError(f"duplicate reference_id: {reference_id}")
        project = _text(row.get("project"), f"references[{index}].project")
        artifact = _text(row.get("artifact"), f"references[{index}].artifact")
        role = _text(row.get("reference_role"), f"references[{index}].reference_role")
        if role not in REFERENCE_ROLES:
            raise TaskContractError(f"references[{index}].reference_role is not recognized")
        link_only = row.get("link_only")
        if not isinstance(link_only, bool):
            raise TaskContractError(f"references[{index}].link_only must be boolean")
        sha = row.get("sha256")
        if role == LINK_ONLY_ROLE:
            if not link_only or sha is not None:
                raise TaskContractError(
                    f"references[{index}] must be link-only with a null sha256 for role {role}"
                )
        else:
            if link_only:
                raise TaskContractError(f"references[{index}].link_only must be false for role {role}")
            if not isinstance(sha, str) or not SHA256_RE.fullmatch(sha):
                raise TaskContractError(
                    f"references[{index}].sha256 must be a lowercase SHA-256"
                )
        path = _safe_project_path(workspace, project, artifact, f"references[{index}]")
        entry = {
            "project": project,
            "artifact": artifact,
            "reference_role": role,
            "link_only": link_only,
            "expected_sha256": sha,
            "actual_sha256": None,
            "verified": None if link_only else False,
        }
        references[reference_id] = entry
        if not link_only:
            if not path.is_file():
                blockers.append(f"references:{reference_id}:missing")
                continue
            raw = path.read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            entry["actual_sha256"] = actual
            if actual != sha:
                blockers.append(f"references:{reference_id}:digest_mismatch")
                continue
            entry["verified"] = True
            pinned_raw[reference_id] = raw

    platforms = {}
    for index, row in enumerate(_list(document.get("platforms"), "platforms")):
        row = _object(row, f"platforms[{index}]")
        if set(row) != PLATFORM_KEYS:
            missing = sorted(PLATFORM_KEYS - set(row))
            extra = sorted(set(row) - PLATFORM_KEYS)
            detail = []
            if missing:
                detail.append("missing " + ",".join(missing))
            if extra:
                detail.append("unexpected " + ",".join(extra))
            raise TaskContractError(f"platforms[{index}] keys invalid: {'; '.join(detail)}")
        platform_id = _text(row.get("platform_id"), f"platforms[{index}].platform_id")
        if platform_id in platforms:
            raise TaskContractError(f"duplicate platform_id: {platform_id}")
        platform_class = _text(row.get("platform_class"), f"platforms[{index}].platform_class")
        if platform_class not in PLATFORM_CLASSES:
            blockers.append(f"platforms:{platform_id}:unknown_platform_class:{platform_class}")
        source_reference_ids = [
            _text(value, f"platforms[{index}].source_reference_ids[]")
            for value in _list(row.get("source_reference_ids"), f"platforms[{index}].source_reference_ids")
        ]
        for reference_id in source_reference_ids:
            if reference_id not in references:
                blockers.append(f"platforms:{platform_id}:unknown_reference:{reference_id}")
        platforms[platform_id] = {
            "platform_class": platform_class,
            "source_reference_ids": source_reference_ids,
        }

    register_index = None
    work_breakdown_ids = None
    farm_tasks = None
    for reference_id, entry in references.items():
        raw = pinned_raw.get(reference_id)
        if raw is None:
            continue
        if entry["reference_role"] == "construction_register":
            register_index = _register_index(raw, f"references:{reference_id}")
        elif entry["reference_role"] == "construction_work_breakdown":
            work_breakdown_ids = _work_breakdown_ids(raw, f"references:{reference_id}")
        elif entry["reference_role"] == "farm_yard_schedule":
            farm_tasks = _farm_task_index(raw, f"references:{reference_id}")

    operations = []
    seen_operations = set()
    construction_records_seen = set()
    lab_receipt_types_seen = set()
    for index, raw_row in enumerate(_list(document.get("operations"), "operations")):
        row = _object(raw_row, f"operations[{index}]")
        if set(row) != OPERATION_KEYS:
            missing = sorted(OPERATION_KEYS - set(row))
            extra = sorted(set(row) - OPERATION_KEYS)
            detail = []
            if missing:
                detail.append("missing " + ",".join(missing))
            if extra:
                detail.append("unexpected " + ",".join(extra))
            raise TaskContractError(f"operations[{index}] keys invalid: {'; '.join(detail)}")
        operation_id = _text(row.get("operation_id"), f"operations[{index}].operation_id")
        if operation_id in seen_operations:
            raise TaskContractError(f"duplicate operation_id: {operation_id}")
        seen_operations.add(operation_id)

        domain = _text(row.get("domain"), f"operations[{index}].domain")
        if domain not in DOMAINS:
            blockers.append(f"operations:{operation_id}:unknown_domain:{domain}")
        platform_id = _text(row.get("platform_id"), f"operations[{index}].platform_id")
        platform = platforms.get(platform_id)
        if platform is None:
            blockers.append(f"operations:{operation_id}:unknown_platform:{platform_id}")
        role_class = _text(row.get("role_class"), f"operations[{index}].role_class")
        task_kind = _text(row.get("task_kind"), f"operations[{index}].task_kind")

        source_reference_ids = [
            _text(value, f"operations[{index}].source_reference_ids[]")
            for value in _list(
                row.get("source_reference_ids"), f"operations[{index}].source_reference_ids"
            )
        ]
        source_record_ids = [
            _text(value, f"operations[{index}].source_record_ids[]")
            for value in _list(row.get("source_record_ids"), f"operations[{index}].source_record_ids")
        ]
        work_package_ids = [
            _text(value, f"operations[{index}].work_package_ids[]")
            for value in _list(row.get("work_package_ids"), f"operations[{index}].work_package_ids")
        ]
        receipt_type = row.get("receipt_type")
        if receipt_type is not None and (
            not isinstance(receipt_type, str) or not receipt_type.strip()
        ):
            raise TaskContractError(
                f"operations[{index}].receipt_type must be null or a non-empty string"
            )

        for flag in REQUIRED_TRUE_FLAGS:
            if row.get(flag) is not True:
                blockers.append(f"operations:{operation_id}:{flag}_must_be_true")
        for flag in REQUIRED_FALSE_FLAGS:
            if row.get(flag) is not False:
                blockers.append(f"operations:{operation_id}:{flag}_must_be_false")

        if not source_reference_ids and domain != "lab_bench_receipt":
            blockers.append(f"operations:{operation_id}:missing_source_reference")
        for reference_id in source_reference_ids:
            if reference_id not in references:
                blockers.append(f"operations:{operation_id}:unknown_reference:{reference_id}")

        if domain == "construction":
            if receipt_type is not None:
                blockers.append(f"operations:{operation_id}:receipt_type_not_allowed")
            if not work_package_ids:
                blockers.append(f"operations:{operation_id}:missing_work_package")
            if not source_record_ids:
                blockers.append(f"operations:{operation_id}:missing_source_record")
            if not _referenced(source_reference_ids, references, "construction_register"):
                blockers.append(
                    f"operations:{operation_id}:construction_register_reference_missing"
                )
            if not _referenced(source_reference_ids, references, "construction_work_breakdown"):
                blockers.append(
                    f"operations:{operation_id}:construction_work_breakdown_reference_missing"
                )
            if register_index is not None:
                for record_id in source_record_ids:
                    register_row = register_index.get(record_id)
                    if register_row is None:
                        blockers.append(
                            f"operations:{operation_id}:unknown_construction_record:{record_id}"
                        )
                        continue
                    if (register_row.get("role_class") or "").strip() != role_class:
                        blockers.append(
                            f"operations:{operation_id}:construction_role_mismatch:{record_id}"
                        )
                    if (register_row.get("work_package") or "").strip() not in work_package_ids:
                        blockers.append(
                            f"operations:{operation_id}:construction_work_package_mismatch:{record_id}"
                        )
                    construction_records_seen.add(record_id)
            if work_breakdown_ids is not None:
                for work_package_id in work_package_ids:
                    if work_package_id not in work_breakdown_ids:
                        blockers.append(
                            f"operations:{operation_id}:unknown_work_package:{work_package_id}"
                        )
        elif domain == "farm":
            if receipt_type is not None:
                blockers.append(f"operations:{operation_id}:receipt_type_not_allowed")
            if work_package_ids:
                blockers.append(f"operations:{operation_id}:work_package_not_allowed")
            if not source_record_ids:
                blockers.append(f"operations:{operation_id}:missing_source_record")
            if not _referenced(source_reference_ids, references, "farm_yard_schedule"):
                blockers.append(
                    f"operations:{operation_id}:farm_yard_schedule_reference_missing"
                )
            if farm_tasks is not None:
                for record_id in source_record_ids:
                    task = farm_tasks.get(record_id)
                    if task is None:
                        blockers.append(f"operations:{operation_id}:unknown_farm_task:{record_id}")
                        continue
                    if (task.get("role_class") or "").strip() != role_class:
                        blockers.append(f"operations:{operation_id}:farm_role_mismatch:{record_id}")
                    expected_class = ROLE_CLASS_PLATFORM_CLASSES.get(role_class)
                    if (
                        platform is not None
                        and expected_class is not None
                        and platform["platform_class"] != expected_class
                    ):
                        blockers.append(
                            f"operations:{operation_id}:farm_platform_class_mismatch:{record_id}"
                        )
        elif domain == "habitat_maintenance":
            if receipt_type is not None:
                blockers.append(f"operations:{operation_id}:receipt_type_not_allowed")
            if work_package_ids:
                blockers.append(f"operations:{operation_id}:work_package_not_allowed")
            if not source_record_ids:
                blockers.append(f"operations:{operation_id}:missing_source_record")
            for record_id in source_record_ids:
                if record_id not in HABITAT_MAINTENANCE_CONCEPTS:
                    blockers.append(
                        f"operations:{operation_id}:unknown_habitat_concept:{record_id}"
                    )
            if not _referenced(source_reference_ids, references, LINK_ONLY_ROLE):
                blockers.append(
                    f"operations:{operation_id}:habitat_maintenance_module_reference_missing"
                )
        else:
            if receipt_type is None:
                blockers.append(f"operations:{operation_id}:receipt_type_missing")
            elif receipt_type not in SUPPORTED_RECEIPT_SCHEMAS:
                blockers.append(
                    f"operations:{operation_id}:unsupported_receipt_type:{receipt_type}"
                )
            else:
                lab_receipt_types_seen.add(receipt_type)
            if work_package_ids:
                blockers.append(f"operations:{operation_id}:work_package_not_allowed")
            if source_record_ids:
                blockers.append(f"operations:{operation_id}:source_record_not_allowed")

        operations.append(
            {
                "operation_id": operation_id,
                "domain": domain,
                "platform_id": platform_id,
                "role_class": role_class,
                "task_kind": task_kind,
                "receipt_type": receipt_type,
            }
        )

    missing_construction = [
        record_id
        for record_id in REQUIRED_CONSTRUCTION_RECORDS
        if record_id not in construction_records_seen
    ]
    if missing_construction:
        blockers.append("coverage:missing_construction_records:" + ",".join(missing_construction))
    normalized_receipt_types_seen = {
        LAB_RECEIPT_TYPE_ALIASES.get(rt, rt) for rt in lab_receipt_types_seen
    }
    missing_receipt_types = [
        receipt_type
        for receipt_type in REQUIRED_LAB_RECEIPT_TYPES
        if receipt_type not in normalized_receipt_types_seen
    ]
    if missing_receipt_types:
        blockers.append("coverage:missing_lab_receipt_types:" + ",".join(missing_receipt_types))

    deduped = list(dict.fromkeys(blockers))
    domain_counts = {
        domain: sum(1 for operation in operations if operation["domain"] == domain)
        for domain in DOMAINS
    }
    return {
        "schema": AUDIT_SCHEMA,
        "registry_id": registry_id,
        "scope": "simulation_only",
        "status": "registry_verified" if not deduped else "blocked",
        "blockers": deduped,
        "references": references,
        "platforms": platforms,
        "operation_count": len(operations),
        "domain_counts": domain_counts,
        "operations": operations,
        "construction_records": sorted(construction_records_seen),
        "receipt_types": sorted(lab_receipt_types_seen),
        "coverage": {
            "required_construction_records": list(REQUIRED_CONSTRUCTION_RECORDS),
            "all_required_construction_records_present": not missing_construction,
            "required_lab_receipt_types": list(REQUIRED_LAB_RECEIPT_TYPES),
            "all_required_lab_receipt_types_present": not missing_receipt_types,
        },
        "gates_unresolved": True,
        "human_review_required": True,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
        "notice": NOTICE,
    }
