#!/usr/bin/env python3
"""Export a deterministic sanitized scheduling fixture for uniStem coursework.

Reads the bundled simulation-only task contract (``examples/inert-tote-handoff.json``)
and multi-site rehearsal matrix (``examples/multisite-rehearsal-matrix.json``) and
writes a sanitized fixture containing only scheduling fields, robot identity,
concept-reference labels and boundary flags. Sibling artifact paths, evidence pins
and any absolute path are never copied into the fixture; the two input digests are
recorded as provenance. uniStem stays link-only: nothing is written outside this
repository.

No third-party dependencies. Exit codes: 0 on success, 2 on a refused or malformed request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from humanoid_robotics.strict_json import load_strict

FIXTURE_SCHEMA = "humanoid-robotics/course-scheduling-fixture/1"
TASK_SCHEMA = "humanoid-robotics/task-rehearsal/1"
MATRIX_SCHEMA = "humanoid-robotics/multisite-rehearsal/1"
DEFAULT_TASK = "examples/inert-tote-handoff.json"
DEFAULT_MATRIX = "examples/multisite-rehearsal-matrix.json"
NOTICE = (
    "Sanitized simulation-only scheduling fixture for formative coursework; "
    "no hardware qualification, physical operation or gate resolution."
)
ABSOLUTE_PATH_RE = re.compile(r"^(?:/|[A-Za-z]:[\\/]|~[\\/])")


class ExportError(ValueError):
    """The fixture cannot be exported from the supplied inputs."""


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ExportError(f"{field} must be a non-empty string")
    return value


def _load_json(path, field):
    document, digest = load_strict(path, field, ExportError)
    if not isinstance(document, dict):
        raise ExportError(f"{field} must be a JSON object")
    return document, digest


def _scan_strings(node, path, hits):
    if isinstance(node, dict):
        for key, value in node.items():
            _scan_strings(key, f"{path}.<key>", hits)
            _scan_strings(value, f"{path}.{key}", hits)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _scan_strings(item, f"{path}[{index}]", hits)
    elif isinstance(node, str):
        if ABSOLUTE_PATH_RE.match(node):
            hits.append(f"absolute_path:{path}")
        if "\\" in node:
            hits.append(f"backslash_path:{path}")
        if any(part == ".." for part in node.split("/")):
            hits.append(f"parent_traversal:{path}")


def _assert_sanitized(fixture):
    hits = []
    _scan_strings(fixture, "$", hits)
    if hits:
        raise ExportError("fixture failed sanitization: " + ", ".join(sorted(set(hits))))


def build_fixture(task_document, task_sha256, task_name, matrix_document, matrix_sha256, matrix_name):
    """Build the deterministic sanitized fixture from the two validated inputs."""
    if task_document.get("schema") != TASK_SCHEMA:
        raise ExportError(f"task contract schema must be {TASK_SCHEMA}")
    if task_document.get("scope") != "simulation_only":
        raise ExportError("task contract scope must be simulation_only")
    task_id = _text(task_document.get("task_id"), "task_id")
    robot = task_document.get("robot")
    if not isinstance(robot, dict):
        raise ExportError("task contract robot must be an object")
    robot_id = _text(robot.get("id"), "robot.id")
    obj = task_document.get("object")
    if not isinstance(obj, dict) or obj.get("inert") is not True:
        raise ExportError("task contract object.inert must be true")
    environment = task_document.get("environment")
    if not isinstance(environment, dict):
        raise ExportError("task contract environment must be an object")
    site = _text(environment.get("site"), "environment.site")
    zone = _text(environment.get("zone"), "environment.zone")
    booking = task_document.get("booking")
    if not isinstance(booking, dict):
        raise ExportError("task contract booking must be an object")
    start_minute = booking.get("start_minute")
    if isinstance(start_minute, bool) or not isinstance(start_minute, int) or start_minute < 0:
        raise ExportError("booking.start_minute must be a nonnegative integer")
    scenario = _text(booking.get("scenario"), "booking.scenario")

    if matrix_document.get("schema") != MATRIX_SCHEMA:
        raise ExportError(f"multisite matrix schema must be {MATRIX_SCHEMA}")
    if matrix_document.get("scope") != "simulation_only":
        raise ExportError("multisite matrix scope must be simulation_only")
    matrix_id = _text(matrix_document.get("matrix_id"), "matrix_id")
    matrix_robot = matrix_document.get("robot")
    if not isinstance(matrix_robot, dict):
        raise ExportError("multisite matrix robot must be an object")
    if _text(matrix_robot.get("id"), "robot.id") != robot_id:
        raise ExportError("task contract and multisite matrix robot ids must match")
    evidence = matrix_document.get("evidence")
    if not isinstance(evidence, dict) or not evidence:
        raise ExportError("multisite matrix evidence must be a non-empty object")
    labels = sorted(evidence)
    projects = set()
    for label in labels:
        reference = evidence[label]
        if not isinstance(reference, dict):
            raise ExportError(f"multisite matrix evidence.{label} must be an object")
        projects.add(_text(reference.get("project"), f"evidence.{label}.project"))

    fixture = {
        "schema": FIXTURE_SCHEMA,
        "fixture_id": f"{robot_id}-course-scheduling-fixture",
        "fixture_version": 1,
        "scope": "simulation_only",
        "sanitized": True,
        "generator": "tools/export_course_fixture.py",
        "notice": NOTICE,
        "robot": {"id": robot_id},
        "scheduling": {
            "task_id": task_id,
            "site": site,
            "zone": zone,
            "start_minute": start_minute,
            "scenario": scenario,
        },
        "multisite": {
            "matrix_id": matrix_id,
            "concept_reference_labels": labels,
            "concept_reference_projects": sorted(projects),
        },
        "source_documents": {
            "multisite_matrix": {
                "artifact_name": Path(matrix_name).name,
                "sha256": matrix_sha256,
            },
            "task_contract": {
                "artifact_name": Path(task_name).name,
                "sha256": task_sha256,
            },
        },
        "boundaries": {
            "human_review_required": True,
            "manufacturing_release": False,
            "physical_operation_authorized": False,
            "simulation_only": True,
        },
    }
    _assert_sanitized(fixture)
    return fixture


def serialize_fixture(fixture):
    """Canonical deterministic serialization with sorted keys and one trailing LF."""
    return json.dumps(
        fixture, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, default=None,
                        help=f"task contract path (default: {DEFAULT_TASK})")
    parser.add_argument("--matrix", type=Path, default=None,
                        help=f"multisite matrix path (default: {DEFAULT_MATRIX})")
    parser.add_argument("--out", type=Path, required=True,
                        help="fresh output path for the sanitized fixture")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing --out path instead of refusing")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT,
                        help="repository root used for the default input paths")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    task_path = args.task if args.task is not None else repo_root / DEFAULT_TASK
    matrix_path = args.matrix if args.matrix is not None else repo_root / DEFAULT_MATRIX
    out_path = args.out

    if out_path.is_symlink():
        parser.exit(2, "course fixture export failed: "
                       f"refusing to write through symlinked --out path: {out_path}\n")
    if out_path.is_dir():
        parser.exit(2, f"course fixture export failed: --out path is a directory: {out_path}\n")
    if out_path.exists() and not args.force:
        parser.exit(2, f"course fixture export failed: refusing to overwrite existing --out path: {out_path}\n")

    try:
        task_document, task_sha256 = _load_json(task_path, "task contract")
        matrix_document, matrix_sha256 = _load_json(matrix_path, "multisite matrix")
        fixture = build_fixture(
            task_document,
            task_sha256,
            task_path.name,
            matrix_document,
            matrix_sha256,
            matrix_path.name,
        )
    except ExportError as error:
        parser.exit(2, f"course fixture export failed: {error}\n")

    payload = serialize_fixture(fixture)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    print(json.dumps(
        {
            "schema": FIXTURE_SCHEMA,
            "status": "exported",
            "out": str(out_path),
            "fixture_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        },
        indent=2,
        allow_nan=False,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
