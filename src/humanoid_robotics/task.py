"""Verify pinned evidence and report blockers for a symbolic humanoid task."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re


SCHEMA = "humanoid-robotics/task-rehearsal/1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
EVIDENCE_KEYS = ("robot_profile", "scheduling_sweep", "storyboard", "course_schedule")


class TaskContractError(ValueError):
    """The task document is malformed and cannot be audited."""


def _object(value, field):
    if not isinstance(value, dict):
        raise TaskContractError(f"{field} must be an object")
    return value


def _list(value, field):
    if not isinstance(value, list):
        raise TaskContractError(f"{field} must be a list")
    return value


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise TaskContractError(f"{field} must be a non-empty string")
    return value


def _number(value, field, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TaskContractError(f"{field} must be numeric")
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise TaskContractError(f"{field} must be finite and at least {minimum}")
    return value


def _safe_project_path(workspace, project, artifact, field):
    if not PROJECT_RE.fullmatch(project):
        raise TaskContractError(f"{field}.project must name one workspace child")
    relative = PurePosixPath(artifact)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise TaskContractError(f"{field}.artifact must stay within its project")
    workspace = Path(workspace).resolve()
    project_path = workspace / project
    if project_path.is_symlink():
        raise TaskContractError(f"{field}.project cannot be a symlink")
    project_root = project_path.resolve()
    if project_root.parent != workspace:
        raise TaskContractError(f"{field}.project must be a direct workspace child")
    path = project_root.joinpath(*relative.parts)
    resolved = path.resolve()
    if not resolved.is_relative_to(project_root) or path.is_symlink():
        raise TaskContractError(f"{field}.artifact escapes its project")
    return path


def _pinned_inputs(document, workspace):
    evidence = _object(document.get("evidence"), "evidence")
    loaded = {}
    blockers = []
    pins = {}
    for key in EVIDENCE_KEYS:
        field = f"evidence.{key}"
        reference = _object(evidence.get(key), field)
        project = _text(reference.get("project"), f"{field}.project")
        artifact = _text(reference.get("artifact"), f"{field}.artifact")
        expected = _text(reference.get("sha256"), f"{field}.sha256")
        if not SHA256_RE.fullmatch(expected):
            raise TaskContractError(f"{field}.sha256 must be a lowercase SHA-256")
        path = _safe_project_path(workspace, project, artifact, field)
        pins[key] = {"project": project, "artifact": artifact, "expected_sha256": expected,
                     "actual_sha256": None, "verified": False}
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


def _json(raw, field):
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TaskContractError(f"{field} is not valid JSON: {error}") from error
    return _object(value, field)


def _storyboard_checks(storyboard, source_name):
    blockers = []
    if storyboard.get("concept_only") is not True:
        blockers.append("storyboard:concept_scope_missing")
    readiness = storyboard.get("physical_readiness", {})
    if not isinstance(readiness, dict) or readiness.get("manufacturing_release") is not False:
        blockers.append("storyboard:manufacturing_boundary_missing")
    objects = _object(storyboard.get("task"), "storyboard.task").get("objects")
    objects = _list(objects, "storyboard.task.objects")
    names = [_text(row.get("name"), "storyboard.task.objects[].name")
             for row in (_object(row, "storyboard.task.objects[]") for row in objects)]
    if names.count(source_name) != 1:
        blockers.append("storyboard:task_object_missing")

    held = None
    acquired = released = 0
    review_after_release = False
    frames = _list(storyboard.get("frames"), "storyboard.frames")
    for index, frame in enumerate(frames):
        frame = _object(frame, f"storyboard.frames[{index}]")
        if frame.get("index") != index:
            raise TaskContractError("storyboard frame indices must be contiguous from zero")
        event = frame.get("event")
        frame_held = frame.get("held_object")
        if event == "grasp":
            if held is not None or not isinstance(frame_held, str) or not frame_held:
                blockers.append("storyboard:invalid_grasp_state")
            held = frame_held
            if held == source_name:
                acquired += 1
        elif event == "release":
            if held is None or frame_held is not None:
                blockers.append("storyboard:invalid_release_state")
            if held == source_name:
                released += 1
            held = None
        elif event == "human_review_required":
            if held is not None or frame_held is not None:
                blockers.append("storyboard:review_while_holding_object")
            if acquired == 1 and released == 1:
                review_after_release = True
        elif event is not None:
            raise TaskContractError(f"storyboard.frames[{index}].event is not recognized")
        elif frame_held != held:
            blockers.append("storyboard:held_object_state_mismatch")
    if acquired != 1 or released != 1:
        blockers.append("storyboard:single_acquire_release_required")
    if held is not None:
        blockers.append("storyboard:object_held_at_end")
    if not review_after_release or not frames or frames[-1].get("event") != "human_review_required":
        blockers.append("storyboard:final_human_review_required")
    return blockers


def audit_task(document, workspace):
    """Return a deterministic report derived from pinned simulation evidence."""
    document = _object(document, "task")
    if document.get("schema") != SCHEMA:
        raise TaskContractError(f"schema must be {SCHEMA}")
    task_id = _text(document.get("task_id"), "task_id")
    if document.get("scope") != "simulation_only":
        raise TaskContractError("scope must be simulation_only")
    robot_id = _text(_object(document.get("robot"), "robot").get("id"), "robot.id")
    object_record = _object(document.get("object"), "object")
    _text(object_record.get("id"), "object.id")
    source_name = _text(object_record.get("source_name"), "object.source_name")
    if object_record.get("inert") is not True:
        raise TaskContractError("object.inert must be true")
    environment = _object(document.get("environment"), "environment")
    site = _text(environment.get("site"), "environment.site")
    zone = _text(environment.get("zone"), "environment.zone")
    if site != "synthetic-earth-farm":
        raise TaskContractError("the seed contract requires the synthetic-earth-farm site")
    booking = _object(document.get("booking"), "booking")
    start = _number(booking.get("start_minute"), "booking.start_minute")
    scenario = _text(booking.get("scenario"), "booking.scenario")

    loaded, pins, blockers = _pinned_inputs(document, workspace)
    duration = requested = credited = None
    if len(loaded) == len(EVIDENCE_KEYS):
        profile = _json(loaded["robot_profile"], "robot profile")
        sweep = _json(loaded["scheduling_sweep"], "scheduling sweep")
        storyboard = _json(loaded["storyboard"], "storyboard")
        try:
            course_rows = list(csv.DictReader(io.StringIO(loaded["course_schedule"].decode("utf-8"))))
        except UnicodeDecodeError as error:
            raise TaskContractError(f"course schedule is not UTF-8: {error}") from error
        if not course_rows or "zone" not in course_rows[0]:
            raise TaskContractError("course schedule has no zone column")

        if profile.get("schema") != "humanoid-robotics/robot-profile/1":
            blockers.append("robot_profile:schema_mismatch")
        if profile.get("id") != robot_id:
            blockers.append("robot_profile:id_mismatch")
        if profile.get("stage") != "digital_concept":
            blockers.append("robot_profile:digital_concept_required")

        if sweep.get("schema") != "synthetic-field-scheduling-sweep/1":
            blockers.append("scheduling_sweep:schema_mismatch")
        assumptions = _object(sweep.get("assumptions"), "scheduling sweep assumptions")
        duration = _number(assumptions.get("task_duration_minutes"), "scheduling duration", minimum=1)
        power = _number(assumptions.get("task_power_kw"), "scheduling power", minimum=0.000001)
        requested = duration * power / 60
        if assumptions.get("zone") != zone:
            blockers.append("scheduling_sweep:zone_mismatch")
        sweep_inputs = _object(sweep.get("inputs"), "scheduling sweep inputs")
        if sweep_inputs.get("course_schedule_sha256") != pins["course_schedule"]["expected_sha256"]:
            blockers.append("scheduling_sweep:course_pin_mismatch")
        if sweep_inputs.get("storyboard_sha256") != pins["storyboard"]["expected_sha256"]:
            blockers.append("scheduling_sweep:storyboard_pin_mismatch")
        candidates = []
        for index, row in enumerate(_list(sweep.get("candidates"), "scheduling sweep candidates")):
            row = _object(row, f"scheduling sweep candidates[{index}]")
            if row.get("farm_start_minute") == start:
                candidates.append(row)
        if len(candidates) != 1:
            blockers.append("scheduling_sweep:candidate_missing")
        else:
            candidate = _object(candidates[0], "scheduling candidate")
            conflicts = _list(candidate.get("conflicts"), "scheduling candidate conflicts")
            if conflicts:
                blockers.append("scheduling_sweep:booking_conflict")
            farm = _object(candidate.get("farm"), "scheduling candidate farm")
            case = farm.get(scenario)
            if not isinstance(case, dict):
                blockers.append("scheduling_sweep:scenario_missing")
            else:
                credited = _number(case.get("credited_kwh"), "scheduling credited energy")
                if credited > requested + 1e-12:
                    blockers.append("scheduling_sweep:credit_exceeds_request")
                if credited + 1e-12 < requested or case.get("eligible") is not True:
                    blockers.append("scheduling_sweep:task_not_eligible")
        blockers.extend(_storyboard_checks(storyboard, source_name))

    return {
        "schema": "humanoid-robotics/task-audit/1",
        "task_id": task_id,
        "robot_id": robot_id,
        "site": site,
        "zone": zone,
        "status": "eligible_for_simulated_rehearsal" if not blockers else "blocked",
        "blockers": blockers,
        "evidence": pins,
        "booking": {"start_minute": start, "end_minute": start + duration if duration is not None else None,
                    "scenario": scenario},
        "energy": {"requested_kwh": requested, "credited_kwh": credited},
        "manufacturing_release": False,
        "physical_operation_authorized": False,
    }
