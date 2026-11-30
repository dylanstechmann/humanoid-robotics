"""Evaluate multi-site simulation-only rehearsal eligibility across Earth, Moon, Mars, and BUNKER-01."""

from __future__ import annotations

import csv
import hashlib
import io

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

SCHEMA = "humanoid-robotics/multisite-rehearsal/1"
AUDIT_SCHEMA = "humanoid-robotics/multisite-audit/1"
EVIDENCE_KEYS = (
    "robot_profile",
    "florida_scenario",
    "florida_yard_schedule",
    "habitat_shared_bus",
    "spaceship_boundary",
    "bunker_robot_interfaces",
    "bunker_quality_gates",
)
EXPECTED_BUNKER_HUMANOID_TASKS = ("RI-015", "RI-019", "RI-020")
PRIORITY_HABITAT_SITES = ("earth-underground", "moon-subsurface", "mars-subsurface")


def _verify_pins(document, workspace, keys):
    evidence = _object(document.get("evidence"), "evidence")
    loaded = {}
    pins = {}
    blockers = []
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


def _evaluate_florida_farm(florida_scenario, yard_schedule):
    blockers = []
    scenario_meta = _object(florida_scenario.get("scenario"), "florida_scenario.scenario")
    location = _text(scenario_meta.get("location_placeholder"), "florida_scenario.scenario.location_placeholder")
    if "no below-grade" not in location.lower() and "above-ground" not in location.lower():
        blockers.append("florida_farm:above_ground_boundary_missing")

    grid_avail = _list(_object(florida_scenario.get("grid"), "florida_scenario.grid").get("available_by_interval"), "florida_scenario.grid.available_by_interval")
    solar_kw = _list(_object(florida_scenario.get("solar"), "florida_scenario.solar").get("power_kw_by_interval"), "florida_scenario.solar.power_kw_by_interval")
    if len(grid_avail) != len(solar_kw) or not grid_avail:
        raise TaskContractError("florida_scenario grid and solar intervals must be non-empty and equal length")

    outage_intervals = [idx for idx, available in enumerate(grid_avail) if available is False]
    peak_solar_kw = max(_number(val, f"florida_scenario.solar[{idx}]", minimum=0) for idx, val in enumerate(solar_kw))

    if yard_schedule.get("schema") != "synthetic-farm-yard-tasks/1":
        blockers.append("florida_farm:yard_schedule_schema_mismatch")
    tasks = _list(yard_schedule.get("tasks"), "florida_yard_schedule.tasks")
    humanoid_tasks = []
    zone_or_charger_conflicts = []

    parsed_tasks = []
    for idx, task in enumerate(tasks):
        task = _object(task, f"florida_yard_schedule.tasks[{idx}]")
        task_id = _text(task.get("task_id"), f"tasks[{idx}].task_id")
        role_class = _text(task.get("role_class"), f"tasks[{idx}].role_class")
        start = int(_number(task.get("start_minute"), f"tasks[{idx}].start_minute", minimum=0))
        end = int(_number(task.get("end_minute"), f"tasks[{idx}].end_minute", minimum=1))
        power_kw = _number(task.get("power_kw"), f"tasks[{idx}].power_kw", minimum=0.000001)
        zone = task.get("zone")
        charger = task.get("charger_id")
        if start >= end or end > 1440:
            raise TaskContractError(f"tasks[{idx}] window must satisfy 0 <= start < end <= 1440")
        entry = {
            "task_id": task_id,
            "role_class": role_class,
            "zone": zone,
            "charger_id": charger,
            "start_minute": start,
            "end_minute": end,
            "power_kw": power_kw,
            "requested_kwh": round(power_kw * (end - start) / 60.0, 6),
        }
        parsed_tasks.append(entry)
        if role_class == "humanoid-concept":
            humanoid_tasks.append(entry)

    for i, first in enumerate(parsed_tasks):
        for second in parsed_tasks[i + 1 :]:
            overlap_start = max(first["start_minute"], second["start_minute"])
            overlap_end = min(first["end_minute"], second["end_minute"])
            if overlap_start >= overlap_end:
                continue
            if first["zone"] and first["zone"] == second["zone"]:
                zone_or_charger_conflicts.append(
                    f"same_zone:{first['zone']}:{first['task_id']}:{second['task_id']}"
                )
            if first["charger_id"] and first["charger_id"] == second["charger_id"]:
                zone_or_charger_conflicts.append(
                    f"shared_charger:{first['charger_id']}:{first['task_id']}:{second['task_id']}"
                )

    if not humanoid_tasks:
        blockers.append("florida_farm:humanoid_task_missing")
    if zone_or_charger_conflicts:
        blockers.append("florida_farm:zone_or_charger_conflict")

    # Verify humanoid task stays outside convective-storm grid outage intervals.
    interval_minutes = 1440 // len(grid_avail)
    humanoid_in_outage = False
    for htask in humanoid_tasks:
        for outage_idx in outage_intervals:
            o_start = outage_idx * interval_minutes
            o_end = (outage_idx + 1) * interval_minutes
            if max(htask["start_minute"], o_start) < min(htask["end_minute"], o_end):
                humanoid_in_outage = True
    if humanoid_in_outage:
        blockers.append("florida_farm:humanoid_task_overlaps_storm_outage")

    return {
        "site_id": "earth-rural-florida-elevated-farm",
        "domain": "agriculture",
        "rehearsal_status": "eligible_for_simulated_rehearsal" if not blockers else "blocked",
        "scope": "simulation_only",
        "below_grade_rooms": False,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "scenario_version": scenario_meta.get("version"),
        "interval_count": len(grid_avail),
        "storm_outage_intervals": outage_intervals,
        "peak_solar_kw": peak_solar_kw,
        "yard_task_count": len(parsed_tasks),
        "humanoid_tasks": humanoid_tasks,
        "zone_or_charger_conflicts": zone_or_charger_conflicts,
        "constraints": [
            "Elevated rural Florida campus concept only; no below-grade rooms and no real site selected.",
            "Midday curtailed solar window is evaluated separately from afternoon convective-storm outage intervals.",
        ],
        "blockers": blockers,
    }, blockers


def _evaluate_habitat_sites(shared_bus, spaceship_boundary):
    blockers = []
    results = []

    if shared_bus.get("schema") != "synthetic-shared-electricity-bus-profiles/1":
        blockers.append("habitat_shared_bus:schema_mismatch")
    settings = _object(shared_bus.get("settings"), "habitat_shared_bus.settings")
    step_hours = _number(settings.get("step_hours"), "habitat_shared_bus.settings.step_hours", minimum=0.1)
    sites = _list(shared_bus.get("sites"), "habitat_shared_bus.sites")
    site_map = {}
    for idx, entry in enumerate(sites):
        entry = _object(entry, f"habitat_shared_bus.sites[{idx}]")
        site_id = _text(entry.get("id"), f"habitat_shared_bus.sites[{idx}].id")
        site_map[site_id] = entry

    for site_id in PRIORITY_HABITAT_SITES:
        site_blockers = []
        entry = site_map.get(site_id)
        if entry is None:
            site_blockers.append(f"habitat_shared_bus:missing_site:{site_id}")
            blockers.extend(site_blockers)
            results.append({
                "site_id": site_id,
                "domain": "subsurface_habitat",
                "rehearsal_status": "blocked",
                "scope": "simulation_only",
                "physical_operation_authorized": False,
                "manufacturing_release": False,
                "blockers": site_blockers,
            })
            continue

        gen_series = [
            _number(val, f"{site_id}.generation_kw_by_interval[{i}]", minimum=0)
            for i, val in enumerate(_list(entry.get("generation_kw_by_interval"), f"{site_id}.generation_kw_by_interval"))
        ]
        if not gen_series:
            raise TaskContractError(f"{site_id}.generation_kw_by_interval must be non-empty")
        storage_cap = _number(entry.get("storage_capacity_kwh"), f"{site_id}.storage_capacity_kwh", minimum=0)
        initial_storage = _number(entry.get("initial_storage_kwh"), f"{site_id}.initial_storage_kwh", minimum=0)
        zero_gen_intervals = sum(1 for kw in gen_series if kw == 0.0)
        low_gen_intervals = sum(1 for kw in gen_series if kw < 1.0)
        min_gen = min(gen_series)
        max_gen = max(gen_series)

        energy_limit_notes = []
        rehearsal_status = "eligible_for_simulated_rehearsal"
        if site_id == "moon-subsurface":
            if zero_gen_intervals == 0:
                site_blockers.append("moon_subsurface:lunar_night_zero_generation_missing")
            energy_limit_notes.append(
                f"Lunar-night energy-spill boundary: {zero_gen_intervals}/{len(gen_series)} intervals at 0.0 kW "
                f"({zero_gen_intervals * step_hours:.1f} h darkness); non-essential robotics restricted to sunlit spill."
            )
            rehearsal_status = (
                "eligible_for_simulated_rehearsal_energy_constrained"
                if not site_blockers
                else "blocked"
            )
        elif site_id == "mars-subsurface":
            if low_gen_intervals == 0:
                site_blockers.append("mars_subsurface:dust_storm_derating_missing")
            energy_limit_notes.append(
                f"Mars dust-storm energy-spill boundary: {low_gen_intervals}/{len(gen_series)} intervals below 1.0 kW "
                f"(min {min_gen} kW vs peak {max_gen} kW); non-essential robotics shed during dust attenuation."
            )
            rehearsal_status = (
                "eligible_for_simulated_rehearsal_energy_constrained"
                if not site_blockers
                else "blocked"
            )
        else:
            energy_limit_notes.append(
                "Earth subsurface shared-bus baseline; resource simulation does not establish habitability or site safety."
            )

        blockers.extend(site_blockers)
        results.append({
            "site_id": site_id,
            "domain": "subsurface_habitat",
            "rehearsal_status": rehearsal_status,
            "scope": "simulation_only",
            "physical_operation_authorized": False,
            "manufacturing_release": False,
            "step_hours": step_hours,
            "interval_count": len(gen_series),
            "min_generation_kw": min_gen,
            "max_generation_kw": max_gen,
            "zero_generation_intervals": zero_gen_intervals,
            "low_generation_intervals_under_1kw": low_gen_intervals,
            "initial_storage_kwh": initial_storage,
            "storage_capacity_kwh": storage_cap,
            "energy_spill_limits": energy_limit_notes,
            "blockers": site_blockers,
        })

    if spaceship_boundary is None:
        return results, blockers

    # Preserve the scope of a supplied deferred-concept record.
    ship_blockers = []
    if spaceship_boundary.get("schema") != "synthetic-habitat-spaceship-scope/1":
        ship_blockers.append("spaceship_boundary:schema_mismatch")
    if spaceship_boundary.get("status") != "deferred_concept_boundary":
        ship_blockers.append("spaceship_boundary:status_must_be_deferred")
    deferred = _object(spaceship_boundary.get("deferred_variant"), "spaceship_boundary.deferred_variant")
    if deferred.get("simulation_ready") is not False:
        ship_blockers.append("spaceship_boundary:simulation_ready_must_be_false")
    if deferred.get("habitability_assessed") is not False:
        ship_blockers.append("spaceship_boundary:habitability_assessed_must_be_false")
    comp_boundary = _object(spaceship_boundary.get("comparison_boundary"), "spaceship_boundary.comparison_boundary")
    for flag in ("may_enter_site_comparison", "may_enter_shared_bus_dispatch", "may_export_support_interface"):
        if comp_boundary.get(flag) is not False:
            ship_blockers.append(f"spaceship_boundary:{flag}_must_be_false")
    missing_ledgers = _list(spaceship_boundary.get("missing_physical_ledgers"), "spaceship_boundary.missing_physical_ledgers")
    ledger_ids = [
        _text(_object(item, f"missing_physical_ledgers[{i}]").get("id"), f"missing_physical_ledgers[{i}].id")
        for i, item in enumerate(missing_ledgers)
    ]
    if not ledger_ids:
        ship_blockers.append("spaceship_boundary:missing_physical_ledgers_empty")

    blockers.extend(ship_blockers)
    results.append({
        "site_id": deferred.get("id", "ship-deep-space"),
        "domain": "spaceship_habitat",
        "rehearsal_status": "deferred_not_eligible" if not ship_blockers else "blocked",
        "scope": "deferred_concept_boundary",
        "simulation_ready": False,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "missing_physical_ledgers": ledger_ids,
        "rationale": spaceship_boundary.get("rationale"),
        "blockers": ship_blockers,
    })

    return results, blockers


def _evaluate_bunker_construction(interface_rows, gate_rows):
    blockers = []
    gates_by_id = {}
    for row in gate_rows:
        gid = row["gateId"].strip()
        if not gid:
            raise TaskContractError("bunker_quality_gates contains empty gateId")
        gates_by_id[gid] = {
            "gate_id": gid,
            "name": row["name"].strip(),
            "status": row["status"].strip(),
        }

    unresolved_all = sorted(gid for gid, info in gates_by_id.items() if info["status"] == "UNRESOLVED")
    resolved_all = sorted(gid for gid, info in gates_by_id.items() if info["status"] != "UNRESOLVED")
    if resolved_all:
        blockers.append(f"bunker_construction:unexpected_resolved_gates:{','.join(resolved_all)}")

    humanoid_entries = []
    seen_task_ids = set()
    for row in interface_rows:
        if row["role_class"].strip() != "humanoid-concept":
            continue
        task_id = row["task_id"].strip()
        seen_task_ids.add(task_id)
        gate_ids = [g.strip() for g in row["human_gate"].split(";") if g.strip()]
        if not gate_ids:
            blockers.append(f"bunker_construction:{task_id}:missing_human_gates")
        gate_statuses = {}
        for gid in gate_ids:
            gate_info = gates_by_id.get(gid)
            if gate_info is None:
                blockers.append(f"bunker_construction:{task_id}:unknown_gate:{gid}")
                gate_statuses[gid] = "MISSING"
            else:
                gate_statuses[gid] = gate_info["status"]
                if gate_info["status"] != "UNRESOLVED":
                    blockers.append(f"bunker_construction:{task_id}:gate_not_unresolved:{gid}")
        if row["evidence_status"].strip() != "concept":
            blockers.append(f"bunker_construction:{task_id}:evidence_status_not_concept")
        humanoid_entries.append({
            "task_id": task_id,
            "work_package": row["work_package"].strip(),
            "role_class": row["role_class"].strip(),
            "autonomy_class": row["autonomy_class"].strip(),
            "evidence_status": row["evidence_status"].strip(),
            "linked_human_gates": gate_statuses,
            "construction_authorized": False,
            "rehearsal_scope": "simulation_only",
        })

    for expected_id in EXPECTED_BUNKER_HUMANOID_TASKS:
        if expected_id not in seen_task_ids:
            blockers.append(f"bunker_construction:missing_humanoid_task:{expected_id}")

    return {
        "site_id": "bunker-01-construction-concept",
        "domain": "construction",
        "rehearsal_status": "simulation_only_construction_gates_blocked" if not blockers else "blocked",
        "scope": "simulation_only",
        "construction_authorized": False,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "total_quality_gates": len(gates_by_id),
        "unresolved_quality_gate_count": len(unresolved_all),
        "unresolved_quality_gates": unresolved_all,
        "humanoid_work_packages": humanoid_entries,
        "constraints": [
            "All BUNKER-01 BG-* human quality gates remain UNRESOLVED; construction authorization is strictly blocked.",
            "RI-015, RI-019, and RI-020 remain concept-only simulation references owned by open-construction-equipment.",
        ],
        "blockers": blockers,
    }, blockers


def audit_multisite(document, workspace):
    """Audit multi-site simulation-only rehearsal eligibility across Earth, Moon, Mars, spaceship, and BUNKER-01."""
    document = _object(document, "multisite contract")
    if document.get("schema") != SCHEMA:
        raise TaskContractError(f"schema must be {SCHEMA}")
    matrix_id = _text(document.get("matrix_id"), "matrix_id")
    if document.get("scope") != "simulation_only":
        raise TaskContractError("scope must be simulation_only")
    robot_id = _text(_object(document.get("robot"), "robot").get("id"), "robot.id")

    evidence = _object(document.get("evidence"), "evidence")
    keys = tuple(key for key in EVIDENCE_KEYS if key != "spaceship_boundary" or key in evidence)
    loaded, pins, blockers = _verify_pins(document, workspace, keys)
    sites_out = []
    summary = None

    if len(loaded) == len(keys):
        profile = _json(loaded["robot_profile"], "robot_profile")
        if profile.get("schema") != "humanoid-robotics/robot-profile/1":
            blockers.append("robot_profile:schema_mismatch")
        if profile.get("id") != robot_id:
            blockers.append("robot_profile:id_mismatch")
        if profile.get("stage") != "digital_concept":
            blockers.append("robot_profile:digital_concept_required")

        florida_scenario = _json(loaded["florida_scenario"], "florida_scenario")
        florida_yard = _json(loaded["florida_yard_schedule"], "florida_yard_schedule")
        shared_bus = _json(loaded["habitat_shared_bus"], "habitat_shared_bus")
        spaceship_boundary = None
        if "spaceship_boundary" in loaded:
            spaceship_boundary = _json(loaded["spaceship_boundary"], "spaceship_boundary")
        interface_rows = _parse_csv(
            loaded["bunker_robot_interfaces"],
            "bunker_robot_interfaces",
            ("task_id", "work_package", "role_class", "autonomy_class", "evidence_status", "human_gate"),
        )
        gate_rows = _parse_csv(
            loaded["bunker_quality_gates"],
            "bunker_quality_gates",
            ("gateId", "name", "status"),
        )

        florida_result, fl_blockers = _evaluate_florida_farm(florida_scenario, florida_yard)
        habitat_results, hab_blockers = _evaluate_habitat_sites(shared_bus, spaceship_boundary)
        bunker_result, bnk_blockers = _evaluate_bunker_construction(interface_rows, gate_rows)

        blockers.extend(fl_blockers)
        blockers.extend(hab_blockers)
        blockers.extend(bnk_blockers)

        sites_out = [florida_result, *habitat_results, bunker_result]
        summary = {
            "total_sites_evaluated": len(sites_out),
            "simulation_rehearsal_eligible_sites": [
                s["site_id"]
                for s in sites_out
                if s["rehearsal_status"] in (
                    "eligible_for_simulated_rehearsal",
                    "eligible_for_simulated_rehearsal_energy_constrained",
                )
            ],
            "simulation_only_gate_blocked_sites": [
                s["site_id"]
                for s in sites_out
                if s["rehearsal_status"] == "simulation_only_construction_gates_blocked"
            ],
            "deferred_not_eligible_sites": [
                s["site_id"]
                for s in sites_out
                if s["rehearsal_status"] == "deferred_not_eligible"
            ],
            "spaceship_deferred_preserved": any(
                s["domain"] == "spaceship_habitat" and s["rehearsal_status"] == "deferred_not_eligible"
                for s in sites_out
            ),
            "bunker_construction_gates_all_unresolved": (
                bunker_result["unresolved_quality_gate_count"] == bunker_result["total_quality_gates"]
                and bunker_result["total_quality_gates"] > 0
            ),
        }

    return {
        "schema": AUDIT_SCHEMA,
        "matrix_id": matrix_id,
        "robot_id": robot_id,
        "scope": "simulation_only",
        "status": "multisite_rehearsal_matrix_verified" if not blockers else "blocked",
        "blockers": blockers,
        "evidence": pins,
        "sites": sites_out,
        "summary": summary,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
    }
