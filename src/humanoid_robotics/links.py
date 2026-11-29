"""Audit pinned file references connecting the humanoid project to its peers."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .task import SHA256_RE, TaskContractError, _list, _object, _safe_project_path, _text


SCHEMA = "humanoid-robotics/portfolio-links/1"
STATUSES = {"active_input", "evidence_reference", "planned_adapter"}


def audit_links(document, workspace):
    document = _object(document, "link manifest")
    if document.get("schema") != SCHEMA:
        raise TaskContractError(f"schema must be {SCHEMA}")
    workspace = Path(workspace).resolve()
    entries = []
    seen = set()
    for index, row in enumerate(_list(document.get("links"), "links")):
        row = _object(row, f"links[{index}]")
        project = _text(row.get("project"), f"links[{index}].project")
        artifact = _text(row.get("artifact"), f"links[{index}].artifact")
        relationship = _text(row.get("relationship"), f"links[{index}].relationship")
        status = _text(row.get("status"), f"links[{index}].status")
        boundary = _text(row.get("boundary"), f"links[{index}].boundary")
        expected = _text(row.get("expected_sha256"), f"links[{index}].expected_sha256")
        if status not in STATUSES:
            raise TaskContractError(f"links[{index}].status is not recognized")
        if not SHA256_RE.fullmatch(expected):
            raise TaskContractError(f"links[{index}].expected_sha256 must be a lowercase SHA-256")
        key = (project, artifact)
        if key in seen:
            raise TaskContractError(f"duplicate project artifact: {project}/{artifact}")
        seen.add(key)
        path = _safe_project_path(workspace, project, artifact, f"links[{index}]")
        exists = path.is_file()
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if exists else None
        entries.append({
            "project": project,
            "artifact": artifact,
            "relationship": relationship,
            "status": status,
            "boundary": boundary,
            "exists": exists,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "matches_pin": actual == expected,
        })
    active = [row for row in entries if row["status"] == "active_input"]
    return {
        "schema": "humanoid-robotics/portfolio-link-audit/1",
        "link_count": len(entries),
        "matching_pin_count": sum(row["matches_pin"] for row in entries),
        "active_inputs_compatible": bool(active) and all(row["matches_pin"] for row in active),
        "missing": [f"{row['project']}/{row['artifact']}" for row in entries if not row["exists"]],
        "mismatched": [f"{row['project']}/{row['artifact']}" for row in entries
                       if row["exists"] and not row["matches_pin"]],
        "links": entries,
    }
