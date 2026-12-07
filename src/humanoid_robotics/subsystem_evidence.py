"""Strict validator and auditor for Stage 2 subsystem evidence ledgers."""

from __future__ import annotations

from datetime import datetime
import hashlib
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

from .settlement_intake import (
    CREATED_AT_RE,
    FORBIDDEN_HOST_PATH_RE,
    FORBIDDEN_TRUE_FLAGS,
    PROTOTYPE_POLLUTION_KEYS,
    WINDOWS_RESERVED_STEMS,
)
from .strict_json import loads_strict
from .task import TaskContractError, _list, _object, _text

SCHEMA = "humanoid-robotics/subsystem-evidence/1"
AUDIT_SCHEMA = "humanoid-robotics/subsystem-evidence-audit/1"
EXPECTED_STAGE = "stage2_subsystem_evidence"
MAX_LEDGER_BYTES = 1_048_576  # 1 MiB

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,95}$")
GATE_ID_RE = re.compile(r"^BG-\d{3}$")

REQUIRED_SUBSYSTEM_CATEGORIES: tuple[str, ...] = (
    "actuator",
    "sensor",
    "compute",
    "power",
    "communications",
)

REQUIRED_PROTECTIVE_FUNCTIONS: tuple[str, ...] = (
    "e_stop_latency",
    "safe_torque_off_passive_limp",
    "thermal_current_cutoffs",
    "stopping_distance_and_time",
)

EXPECTED_BUNKER_GATE_IDS: tuple[str, ...] = tuple(f"BG-{i:03d}" for i in range(1, 16))

ALLOWED_CANDIDATE_STATUSES = frozenset((
    "unmeasured_candidate",
    "bench_measured",
    "failed",
    "retired",
))

MEASURED_PROVENANCES = frozenset((
    "bench_measurement",
    "calibrated_lab_test",
    "certified_test_stand",
))

UNMEASURED_OR_SIM_PROVENANCES = frozenset((
    "manufacturer_datasheet_unmeasured",
    "simulation_only",
    "nominal_design_input",
))

ALLOWED_MEASUREMENT_PROVENANCES = MEASURED_PROVENANCES | UNMEASURED_OR_SIM_PROVENANCES

ALLOWED_FAILURE_SEVERITIES = frozenset(("low", "medium", "high", "critical"))
ALLOWED_MITIGATION_STATUSES = frozenset(("open", "mitigated_unverified", "verified_mitigated"))

ALLOWED_REVIEWER_ROLES = frozenset((
    "pending_owner",
    "owner",
    "independent_reviewer",
    "agent_automated",
))
ALLOWED_REVIEWER_STATUSES = frozenset((
    "pending_owner_review",
    "reviewed_preliminary",
    "approved_bench_evidence",
    "rejected",
))

ALLOWED_PROTECTIVE_STATUSES = frozenset(("unmeasured", "bench_measured", "failed"))
VALID_PROTECTIVE_MEASURED_SOURCES = frozenset((
    "dedicated_safety_bench_test",
    "certified_safety_test_stand",
))
ALLOWED_PROTECTIVE_SOURCE_TYPES = frozenset(("none",)) | VALID_PROTECTIVE_MEASURED_SOURCES

FORBIDDEN_PROTECTIVE_SOURCE_TYPES = frozenset((
    "ordinary_task_benchmark",
    "benchmark-result/1",
    "humanoid-robotics/benchmark-result/1",
    "benchmark-suite/1",
    "humanoid-robotics/benchmark-suite/1",
    "benchmark-matrix/1",
    "humanoid-robotics/benchmark-matrix/1",
    "simulation_only",
    "settlement-sim/contribution/1",
))

FORBIDDEN_PROTECTIVE_REF_TOKENS: tuple[str, ...] = (
    "benchmark-result/1",
    "benchmark-suite/1",
    "benchmark-matrix/1",
    "ordinary_task_benchmark",
    "ordinary-task-benchmark",
    "task_benchmark",
    "locomotion_benchmark",
    "dexterous_manipulation",
    "thermal_wear_stress",
    "vascular_skin_flex",
    "benchmarks/",
    "benchmark_run",
    "covering_trade",
    "smoke_untrained",
    "smoke_short_run",
    "simulation_only",
    "sim_only",
    "mujoco",
    "workbench_reach_qp",
    "settlement-sim/",
    "settlement_runs",
)

PLACEHOLDER_REVIEWER_TOKENS: frozenset[str] = frozenset((
    "unassigned",
    "pending",
    "synthetic",
    "agent",
    "automated",
    "placeholder",
    "unknown",
    "tbd",
    "none",
    "n/a",
    "bot",
    "auto",
    "ai",
))

REQUIRED_TOP_LEVEL_KEYS = frozenset((
    "schema",
    "ledger_id",
    "robot_id",
    "stage",
    "updated_at",
    "boundaries",
    "subsystems",
    "protective_functions_and_stopping",
    "notes",
))

REQUIRED_BOUNDARY_KEYS = frozenset((
    "simulation_only",
    "physical_operation_authorized",
    "manufacturing_release",
    "human_review_required",
    "gates_unresolved",
    "unresolved_gate_ids",
))

REQUIRED_CANDIDATE_KEYS = frozenset((
    "candidate_id",
    "name",
    "status",
    "specification_reference",
    "bench_measurements",
    "failures",
    "reviewer",
    "notes",
))

REQUIRED_MEASUREMENT_KEYS = frozenset((
    "metric",
    "value",
    "unit",
    "uncertainty",
    "measurement_provenance",
    "recorded_at",
    "test_rig_id",
))

ALLOWED_UNCERTAINTY_KEYS = frozenset((
    "lower",
    "upper",
    "std",
    "confidence_level",
    "method",
))

REQUIRED_FAILURE_KEYS = frozenset((
    "failure_id",
    "mode",
    "severity",
    "occurred_at",
    "description",
    "mitigation_status",
))

REQUIRED_REVIEWER_KEYS = frozenset((
    "identity",
    "role",
    "status",
    "reviewed_at",
))

REQUIRED_PROTECTIVE_BLOCK_KEYS = frozenset((
    "separate_from_task_benchmarks",
    "ordinary_task_benchmarks_accepted_as_proof",
    "functions",
))

REQUIRED_PROTECTIVE_FN_KEYS = frozenset((
    "status",
    "evidence_source_type",
    "measurements",
    "references",
    "failures",
    "reviewer",
    "notes",
))


def _is_ascii_printable(text: str) -> bool:
    return all(32 <= ord(ch) <= 126 for ch in text)


def _has_disallowed_control(text: str, *, allow_newline: bool = False) -> bool:
    for ch in text:
        if allow_newline and ch == "\n":
            continue
        code = ord(ch)
        if code < 32 or code == 127 or 0x80 <= code <= 0x9F or unicodedata.category(ch).startswith("C"):
            return True
    return False


def _validate_identifier(value: Any, field: str) -> str:
    text = _text(value, field)
    if ".." in text:
        raise TaskContractError(f"{field} must not contain '..'")
    if not ID_RE.fullmatch(text):
        raise TaskContractError(f"{field} must match ^[A-Za-z0-9][A-Za-z0-9._-]{{2,95}}$")
    if (
        text.lower() in PROTOTYPE_POLLUTION_KEYS
        or text.split(".", 1)[0].upper() in WINDOWS_RESERVED_STEMS
    ):
        raise TaskContractError(f"{field} uses a forbidden or reserved stem")
    return text


def _validate_utc_timestamp(value: Any, field: str) -> str:
    text = _text(value, field)
    if not CREATED_AT_RE.fullmatch(text):
        raise TaskContractError(f"{field} must be ISO-8601 UTC YYYY-MM-DDTHH:MM:SSZ")
    try:
        datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise TaskContractError(f"{field} is not a valid UTC timestamp: {exc}") from exc
    return text


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TaskContractError(f"{field} must be numeric")
    out = float(value)
    if not math.isfinite(out):
        raise TaskContractError(f"{field} must be finite")
    return out


def _validate_notes(value: Any, field: str, *, max_len: int = 2048) -> str:
    if not isinstance(value, str):
        raise TaskContractError(f"{field} must be a string")
    if len(value) > max_len:
        raise TaskContractError(f"{field} must be <= {max_len} chars")
    if _has_disallowed_control(value, allow_newline=True):
        raise TaskContractError(f"{field} contains disallowed control character")
    if not value.isascii():
        raise TaskContractError(f"{field} must be pure ASCII")
    return value


def _scan_recursive(node: Any, path: str) -> None:
    if isinstance(node, dict):
        for key, val in node.items():
            if not isinstance(key, str):
                raise TaskContractError(f"JSON object key must be a string at {path}")
            if key.lower() in PROTOTYPE_POLLUTION_KEYS:
                raise TaskContractError(f"forbidden prototype-pollution key at {path}.{key}")
            if _has_disallowed_control(key, allow_newline=False):
                raise TaskContractError(f"disallowed control character in key at {path}.{key}")
            if not key.isascii():
                raise TaskContractError(f"non-ASCII key at {path}.{key}")
            if FORBIDDEN_HOST_PATH_RE.search(key):
                raise TaskContractError(f"forbidden host path in key at {path}.{key}")
            if key in FORBIDDEN_TRUE_FLAGS and val is True:
                raise TaskContractError(f"forbidden true flag at {path}.{key}")
            _scan_recursive(val, f"{path}.{key}")
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _scan_recursive(item, f"{path}[{idx}]")
    elif isinstance(node, float):
        if not math.isfinite(node):
            raise TaskContractError(f"non-finite number at {path}")
    elif isinstance(node, str):
        allow_nl = path.endswith(".notes")
        if _has_disallowed_control(node, allow_newline=allow_nl):
            raise TaskContractError(f"disallowed control character in string at {path}")
        if not node.isascii():
            raise TaskContractError(f"non-ASCII string at {path}")
        if FORBIDDEN_HOST_PATH_RE.search(node):
            raise TaskContractError(f"forbidden host path in string at {path}")


def _validate_measurement(
    raw: Any,
    field: str,
    *,
    require_measured_provenance: bool,
    forbid_measured_provenance: bool = False,
    forbid_benchmark_or_sim: bool = False,
) -> dict[str, Any]:
    meas = _object(raw, field)
    if set(meas.keys()) != REQUIRED_MEASUREMENT_KEYS:
        missing = sorted(REQUIRED_MEASUREMENT_KEYS - set(meas.keys()))
        extra = sorted(set(meas.keys()) - REQUIRED_MEASUREMENT_KEYS)
        parts = []
        if missing:
            parts.append("missing=" + ",".join(missing))
        if extra:
            parts.append("extra=" + ",".join(extra))
        raise TaskContractError(f"{field} key mismatch ({'; '.join(parts)})")

    metric = _text(meas.get("metric"), f"{field}.metric")
    if len(metric) > 128 or not _is_ascii_printable(metric):
        raise TaskContractError(f"{field}.metric must be <= 128 printable ASCII chars")
    val = _finite_number(meas.get("value"), f"{field}.value")
    unit = _text(meas.get("unit"), f"{field}.unit")
    if len(unit) > 64 or not _is_ascii_printable(unit):
        raise TaskContractError(f"{field}.unit must be <= 64 printable ASCII chars")

    unc = _object(meas.get("uncertainty"), f"{field}.uncertainty")
    if not unc:
        raise TaskContractError(f"{field}.uncertainty must specify explicit bounds (lower/upper or std)")
    extra_unc = sorted(set(unc.keys()) - ALLOWED_UNCERTAINTY_KEYS)
    if extra_unc:
        raise TaskContractError(f"{field}.uncertainty has unexpected keys: {', '.join(extra_unc)}")

    has_interval = "lower" in unc or "upper" in unc
    has_std = "std" in unc
    if not has_interval and not has_std:
        raise TaskContractError(f"{field}.uncertainty must provide (lower, upper) and/or std")
    if has_interval:
        if "lower" not in unc or "upper" not in unc:
            raise TaskContractError(f"{field}.uncertainty interval requires both 'lower' and 'upper'")
        lo = _finite_number(unc["lower"], f"{field}.uncertainty.lower")
        hi = _finite_number(unc["upper"], f"{field}.uncertainty.upper")
        if lo > hi:
            raise TaskContractError(f"{field}.uncertainty.lower ({lo}) > upper ({hi})")
        if val < lo or val > hi:
            raise TaskContractError(
                f"{field}.value ({val}) must lie within uncertainty interval [{lo}, {hi}]"
            )
    if has_std:
        std = _finite_number(unc["std"], f"{field}.uncertainty.std")
        if std < 0.0:
            raise TaskContractError(f"{field}.uncertainty.std must be >= 0")
    if "confidence_level" in unc and unc["confidence_level"] is not None:
        cl = _finite_number(unc["confidence_level"], f"{field}.uncertainty.confidence_level")
        if not (0.0 < cl < 1.0):
            raise TaskContractError(f"{field}.uncertainty.confidence_level must be in (0, 1)")
    method_low = ""
    if "method" in unc and unc["method"] is not None:
        method_low = _text(unc["method"], f"{field}.uncertainty.method").lower()

    prov = _text(meas.get("measurement_provenance"), f"{field}.measurement_provenance")
    if prov not in ALLOWED_MEASUREMENT_PROVENANCES:
        raise TaskContractError(
            f"{field}.measurement_provenance must be one of {sorted(ALLOWED_MEASUREMENT_PROVENANCES)!r}"
        )
    if require_measured_provenance and prov not in MEASURED_PROVENANCES:
        raise TaskContractError(
            f"{field}.measurement_provenance {prov!r} is not accepted as measured bench evidence"
        )
    if forbid_measured_provenance and prov in MEASURED_PROVENANCES:
        raise TaskContractError(
            f"{field}.measurement_provenance {prov!r} contradicts unmeasured status"
        )

    _validate_utc_timestamp(meas.get("recorded_at"), f"{field}.recorded_at")
    rig_id = _text(meas.get("test_rig_id"), f"{field}.test_rig_id")
    if len(rig_id) > 128 or not _is_ascii_printable(rig_id):
        raise TaskContractError(f"{field}.test_rig_id must be <= 128 printable ASCII chars")

    rig_low = rig_id.lower()
    if prov in MEASURED_PROVENANCES and ("simulation" in rig_low or "benchmark" in rig_low):
        raise TaskContractError(
            f"{field}.test_rig_id {rig_id!r} cannot claim simulation/benchmark as measured bench rig"
        )
    if forbid_benchmark_or_sim:
        if prov in UNMEASURED_OR_SIM_PROVENANCES:
            raise TaskContractError(
                f"{field}.measurement_provenance {prov!r} is forbidden as protective/stopping proof"
            )
        if "simulation" in method_low or "benchmark" in method_low:
            raise TaskContractError(
                f"{field}.uncertainty.method cannot cite simulation or benchmark as protective proof"
            )
        metric_low = metric.lower()
        for tok in FORBIDDEN_PROTECTIVE_REF_TOKENS:
            if tok in rig_low or tok in metric_low or tok in method_low:
                raise TaskContractError(
                    f"{field} cites ordinary task benchmark or simulation token {tok!r} as protective proof"
                )
    return meas


def _validate_failures(raw_list: Any, field: str, *, require_non_empty: bool) -> list[dict[str, Any]]:
    items = _list(raw_list, field)
    if require_non_empty and not items:
        raise TaskContractError(f"{field} must record at least one failure when status is 'failed'")
    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, raw in enumerate(items):
        entry_field = f"{field}[{idx}]"
        obj = _object(raw, entry_field)
        if set(obj.keys()) != REQUIRED_FAILURE_KEYS:
            raise TaskContractError(
                f"{entry_field} must contain exact keys {sorted(REQUIRED_FAILURE_KEYS)!r}"
            )
        fid = _validate_identifier(obj.get("failure_id"), f"{entry_field}.failure_id")
        if fid in seen_ids:
            raise TaskContractError(f"{entry_field}: duplicate failure_id {fid!r}")
        seen_ids.add(fid)
        _text(obj.get("mode"), f"{entry_field}.mode")
        sev = _text(obj.get("severity"), f"{entry_field}.severity")
        if sev not in ALLOWED_FAILURE_SEVERITIES:
            raise TaskContractError(
                f"{entry_field}.severity must be one of {sorted(ALLOWED_FAILURE_SEVERITIES)!r}"
            )
        _validate_utc_timestamp(obj.get("occurred_at"), f"{entry_field}.occurred_at")
        _text(obj.get("description"), f"{entry_field}.description")
        mit = _text(obj.get("mitigation_status"), f"{entry_field}.mitigation_status")
        if mit not in ALLOWED_MITIGATION_STATUSES:
            raise TaskContractError(
                f"{entry_field}.mitigation_status must be one of {sorted(ALLOWED_MITIGATION_STATUSES)!r}"
            )
        validated.append(obj)
    return validated


def _is_placeholder_reviewer_identity(identity: str) -> bool:
    low = identity.strip().lower()
    if not low:
        return True
    if low in PLACEHOLDER_REVIEWER_TOKENS:
        return True
    tokens = [tok for tok in re.split(r"[^a-z0-9/]+", low) if tok]
    if not tokens:
        return True
    return any(tok in PLACEHOLDER_REVIEWER_TOKENS for tok in tokens)


def _validate_reviewer(
    raw: Any,
    field: str,
    *,
    entry_status: str,
    has_measured_evidence: bool,
) -> dict[str, Any]:
    rev = _object(raw, field)
    if set(rev.keys()) != REQUIRED_REVIEWER_KEYS:
        raise TaskContractError(
            f"{field} must contain exact keys {sorted(REQUIRED_REVIEWER_KEYS)!r}"
        )
    identity = _text(rev.get("identity"), f"{field}.identity")
    if len(identity) > 128 or not _is_ascii_printable(identity):
        raise TaskContractError(f"{field}.identity must be <= 128 printable ASCII chars")

    role = _text(rev.get("role"), f"{field}.role")
    if role not in ALLOWED_REVIEWER_ROLES:
        raise TaskContractError(f"{field}.role must be one of {sorted(ALLOWED_REVIEWER_ROLES)!r}")

    status = _text(rev.get("status"), f"{field}.status")
    if status not in ALLOWED_REVIEWER_STATUSES:
        raise TaskContractError(f"{field}.status must be one of {sorted(ALLOWED_REVIEWER_STATUSES)!r}")

    reviewed_at = rev.get("reviewed_at")
    if status == "pending_owner_review":
        if reviewed_at is not None:
            raise TaskContractError(f"{field}.reviewed_at must be null when status is 'pending_owner_review'")
    else:
        if reviewed_at is None:
            raise TaskContractError(f"{field}.reviewed_at is required when status is {status!r}")
        _validate_utc_timestamp(reviewed_at, f"{field}.reviewed_at")
        if role == "pending_owner":
            raise TaskContractError(f"{field}.role cannot be 'pending_owner' when status is {status!r}")
        if _is_placeholder_reviewer_identity(identity):
            raise TaskContractError(
                f"{field}.identity {identity!r} cannot record non-pending sign-off status {status!r}"
            )

    if status == "approved_bench_evidence":
        if entry_status != "bench_measured" or not has_measured_evidence:
            raise TaskContractError(
                f"{field}: cannot record 'approved_bench_evidence' on unmeasured/simulation-only entry "
                f"(status={entry_status!r})"
            )
        if role not in ("owner", "independent_reviewer"):
            raise TaskContractError(
                f"{field}: 'approved_bench_evidence' requires role 'owner' or 'independent_reviewer', got {role!r}"
            )

    if entry_status in ("unmeasured_candidate", "unmeasured") and status == "approved_bench_evidence":
        raise TaskContractError(
            f"{field}: fake reviewer sign-off rejected on unmeasured entry"
        )

    return rev


def validate_subsystem_evidence_doc(
    doc: Any,
    *,
    raw_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Validate a ``humanoid-robotics/subsystem-evidence/1`` ledger fail-closed."""
    if raw_bytes is not None:
        if len(raw_bytes) > MAX_LEDGER_BYTES:
            raise TaskContractError(
                f"subsystem evidence exceeds {MAX_LEDGER_BYTES} byte limit ({len(raw_bytes)} bytes)"
            )
        if b"\x00" in raw_bytes:
            raise TaskContractError("subsystem evidence contains raw NUL byte")
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TaskContractError(f"subsystem evidence is not valid UTF-8: {exc}") from exc
        if not raw_text.isascii():
            raise TaskContractError("subsystem evidence must be pure ASCII")
        if FORBIDDEN_HOST_PATH_RE.search(raw_text):
            raise TaskContractError("subsystem evidence contains forbidden host path")

    doc = _object(doc, "subsystem evidence")
    _scan_recursive(doc, "$")

    if doc.get("schema") != SCHEMA:
        raise TaskContractError(f"schema must be {SCHEMA!r}")

    missing = sorted(REQUIRED_TOP_LEVEL_KEYS - set(doc.keys()))
    if missing:
        raise TaskContractError(f"missing required top-level keys: {', '.join(missing)}")
    extra = sorted(set(doc.keys()) - REQUIRED_TOP_LEVEL_KEYS)
    if extra:
        raise TaskContractError(f"unexpected top-level keys: {', '.join(extra)}")

    ledger_id = _validate_identifier(doc.get("ledger_id"), "ledger_id")
    robot_id = _validate_identifier(doc.get("robot_id"), "robot_id")
    if doc.get("stage") != EXPECTED_STAGE:
        raise TaskContractError(f"stage must be {EXPECTED_STAGE!r}")
    updated_at = _validate_utc_timestamp(doc.get("updated_at"), "updated_at")
    _validate_notes(doc.get("notes"), "notes", max_len=4096)

    # Mandatory safety and gate boundaries.
    boundaries = _object(doc.get("boundaries"), "boundaries")
    if set(boundaries.keys()) != REQUIRED_BOUNDARY_KEYS:
        raise TaskContractError(
            f"boundaries must contain exact keys {sorted(REQUIRED_BOUNDARY_KEYS)!r}"
        )
    if boundaries.get("simulation_only") is not True:
        raise TaskContractError("boundaries.simulation_only must be boolean true")
    if boundaries.get("physical_operation_authorized") is not False:
        raise TaskContractError("boundaries.physical_operation_authorized must be boolean false")
    if boundaries.get("manufacturing_release") is not False:
        raise TaskContractError("boundaries.manufacturing_release must be boolean false")
    if boundaries.get("human_review_required") is not True:
        raise TaskContractError("boundaries.human_review_required must be boolean true")
    if boundaries.get("gates_unresolved") is not True:
        raise TaskContractError("boundaries.gates_unresolved must be boolean true")

    raw_gates = _list(boundaries.get("unresolved_gate_ids"), "boundaries.unresolved_gate_ids")
    gate_ids: list[str] = []
    seen_gates: set[str] = set()
    for idx, gid in enumerate(raw_gates):
        gtext = _text(gid, f"boundaries.unresolved_gate_ids[{idx}]")
        if not GATE_ID_RE.fullmatch(gtext):
            raise TaskContractError(f"invalid gate ID {gtext!r} in boundaries.unresolved_gate_ids")
        if gtext in seen_gates:
            raise TaskContractError(f"duplicate gate ID {gtext!r} in boundaries.unresolved_gate_ids")
        seen_gates.add(gtext)
        gate_ids.append(gtext)
    missing_gates = sorted(set(EXPECTED_BUNKER_GATE_IDS) - seen_gates)
    if missing_gates:
        raise TaskContractError(
            f"boundaries.unresolved_gate_ids must preserve all BG-001..BG-015 gates; missing: {', '.join(missing_gates)}"
        )

    # Validate all 5 Stage 2 roadmap subsystem categories.
    subsystems = _object(doc.get("subsystems"), "subsystems")
    expected_cat_set = set(REQUIRED_SUBSYSTEM_CATEGORIES)
    if set(subsystems.keys()) != expected_cat_set:
        missing_cats = sorted(expected_cat_set - set(subsystems.keys()))
        extra_cats = sorted(set(subsystems.keys()) - expected_cat_set)
        msg_parts = []
        if missing_cats:
            msg_parts.append("missing categories: " + ", ".join(missing_cats))
        if extra_cats:
            msg_parts.append("unexpected categories: " + ", ".join(extra_cats))
        raise TaskContractError(f"subsystems mismatch ({'; '.join(msg_parts)})")

    seen_candidate_ids: set[str] = set()
    category_counts: dict[str, int] = {}
    measured_categories: list[str] = []
    unmeasured_categories: list[str] = []
    missing_blockers: list[str] = []

    for cat in REQUIRED_SUBSYSTEM_CATEGORIES:
        entries = _list(subsystems.get(cat), f"subsystems.{cat}")
        if not entries:
            raise TaskContractError(f"subsystems.{cat} must contain at least one candidate entry")
        category_counts[cat] = len(entries)
        cat_has_approved_measured = False

        for idx, raw_cand in enumerate(entries):
            cfield = f"subsystems.{cat}[{idx}]"
            cand = _object(raw_cand, cfield)
            if set(cand.keys()) != REQUIRED_CANDIDATE_KEYS:
                missing_ck = sorted(REQUIRED_CANDIDATE_KEYS - set(cand.keys()))
                extra_ck = sorted(set(cand.keys()) - REQUIRED_CANDIDATE_KEYS)
                raise TaskContractError(
                    f"{cfield} key mismatch (missing={missing_ck}, extra={extra_ck})"
                )

            cid = _validate_identifier(cand.get("candidate_id"), f"{cfield}.candidate_id")
            if cid in seen_candidate_ids:
                raise TaskContractError(f"{cfield}: duplicate candidate_id {cid!r}")
            seen_candidate_ids.add(cid)

            _text(cand.get("name"), f"{cfield}.name")
            _text(cand.get("specification_reference"), f"{cfield}.specification_reference")
            _validate_notes(cand.get("notes"), f"{cfield}.notes", max_len=2048)

            cstatus = _text(cand.get("status"), f"{cfield}.status")
            if cstatus not in ALLOWED_CANDIDATE_STATUSES:
                raise TaskContractError(
                    f"{cfield}.status must be one of {sorted(ALLOWED_CANDIDATE_STATUSES)!r}"
                )

            raw_meas = _list(cand.get("bench_measurements"), f"{cfield}.bench_measurements")
            if cstatus == "bench_measured" and not raw_meas:
                raise TaskContractError(
                    f"{cfield}: status 'bench_measured' requires at least one bench_measurements entry"
                )
            measured_count = 0
            for m_idx, m_raw in enumerate(raw_meas):
                m_obj = _validate_measurement(
                    m_raw,
                    f"{cfield}.bench_measurements[{m_idx}]",
                    require_measured_provenance=(cstatus == "bench_measured"),
                    forbid_measured_provenance=(cstatus == "unmeasured_candidate"),
                    forbid_benchmark_or_sim=False,
                )
                if m_obj["measurement_provenance"] in MEASURED_PROVENANCES:
                    measured_count += 1

            failures = _validate_failures(
                cand.get("failures"),
                f"{cfield}.failures",
                require_non_empty=(cstatus == "failed"),
            )
            has_open_critical = any(
                f["severity"] == "critical" and f["mitigation_status"] != "verified_mitigated"
                for f in failures
            )
            reviewer = _validate_reviewer(
                cand.get("reviewer"),
                f"{cfield}.reviewer",
                entry_status=cstatus,
                has_measured_evidence=(measured_count > 0),
            )

            if (
                cstatus == "bench_measured"
                and measured_count > 0
                and reviewer["status"] == "approved_bench_evidence"
                and not has_open_critical
            ):
                cat_has_approved_measured = True

            if has_open_critical:
                missing_blockers.append(f"subsystem:{cat}:{cid}:open_critical_failure")

        if cat_has_approved_measured:
            measured_categories.append(cat)
        else:
            unmeasured_categories.append(cat)
            missing_blockers.append(f"subsystem:{cat}:no_approved_bench_measurement")

    # Separate top-level protective functions and stopping evidence block.
    prot = _object(
        doc.get("protective_functions_and_stopping"),
        "protective_functions_and_stopping",
    )
    if set(prot.keys()) != REQUIRED_PROTECTIVE_BLOCK_KEYS:
        raise TaskContractError(
            "protective_functions_and_stopping must contain exact keys "
            f"{sorted(REQUIRED_PROTECTIVE_BLOCK_KEYS)!r}"
        )
    if prot.get("separate_from_task_benchmarks") is not True:
        raise TaskContractError(
            "protective_functions_and_stopping.separate_from_task_benchmarks must be true"
        )
    if prot.get("ordinary_task_benchmarks_accepted_as_proof") is not False:
        raise TaskContractError(
            "protective_functions_and_stopping.ordinary_task_benchmarks_accepted_as_proof must be false"
        )

    funcs = _object(prot.get("functions"), "protective_functions_and_stopping.functions")
    expected_fn_set = set(REQUIRED_PROTECTIVE_FUNCTIONS)
    if set(funcs.keys()) != expected_fn_set:
        missing_fns = sorted(expected_fn_set - set(funcs.keys()))
        extra_fns = sorted(set(funcs.keys()) - expected_fn_set)
        raise TaskContractError(
            f"protective_functions_and_stopping.functions mismatch "
            f"(missing={missing_fns}, extra={extra_fns})"
        )

    protective_status: dict[str, str] = {}
    all_protective_complete = True

    for fn_name in REQUIRED_PROTECTIVE_FUNCTIONS:
        ffield = f"protective_functions_and_stopping.functions.{fn_name}"
        fobj = _object(funcs.get(fn_name), ffield)
        if set(fobj.keys()) != REQUIRED_PROTECTIVE_FN_KEYS:
            raise TaskContractError(
                f"{ffield} must contain exact keys {sorted(REQUIRED_PROTECTIVE_FN_KEYS)!r}"
            )
        fstatus = _text(fobj.get("status"), f"{ffield}.status")
        if fstatus not in ALLOWED_PROTECTIVE_STATUSES:
            raise TaskContractError(
                f"{ffield}.status must be one of {sorted(ALLOWED_PROTECTIVE_STATUSES)!r}"
            )

        src_type = _text(fobj.get("evidence_source_type"), f"{ffield}.evidence_source_type")
        if src_type in FORBIDDEN_PROTECTIVE_SOURCE_TYPES:
            raise TaskContractError(
                f"{ffield}.evidence_source_type {src_type!r} is forbidden: "
                "ordinary task benchmarks and simulation-only runs cannot prove protective/stopping functions"
            )
        if src_type not in ALLOWED_PROTECTIVE_SOURCE_TYPES:
            raise TaskContractError(
                f"{ffield}.evidence_source_type must be one of {sorted(ALLOWED_PROTECTIVE_SOURCE_TYPES)!r}"
            )

        raw_refs = _list(fobj.get("references"), f"{ffield}.references")
        for r_idx, ref_val in enumerate(raw_refs):
            ref_text = _text(ref_val, f"{ffield}.references[{r_idx}]")
            ref_low = ref_text.lower()
            for tok in FORBIDDEN_PROTECTIVE_REF_TOKENS:
                if tok in ref_low:
                    raise TaskContractError(
                        f"{ffield}.references[{r_idx}] cites forbidden benchmark/simulation token {tok!r}"
                    )

        raw_fmeas = _list(fobj.get("measurements"), f"{ffield}.measurements")
        if fstatus == "unmeasured":
            if src_type != "none":
                raise TaskContractError(
                    f"{ffield}.evidence_source_type must be 'none' when status is 'unmeasured'"
                )
            if raw_fmeas:
                raise TaskContractError(
                    f"{ffield}.measurements must be empty when status is 'unmeasured'"
                )
            if raw_refs:
                raise TaskContractError(
                    f"{ffield}.references must be empty when status is 'unmeasured'"
                )
        elif fstatus == "bench_measured":
            if src_type not in VALID_PROTECTIVE_MEASURED_SOURCES:
                raise TaskContractError(
                    f"{ffield}.evidence_source_type must be one of "
                    f"{sorted(VALID_PROTECTIVE_MEASURED_SOURCES)!r} when status is 'bench_measured'"
                )
            if not raw_fmeas:
                raise TaskContractError(
                    f"{ffield}.measurements must be non-empty when status is 'bench_measured'"
                )
            if not raw_refs:
                raise TaskContractError(
                    f"{ffield}.references must cite at least one dedicated safety test record when status is 'bench_measured'"
                )
        elif fstatus == "failed" and src_type == "none" and (raw_fmeas or raw_refs):
            raise TaskContractError(
                f"{ffield}.evidence_source_type cannot be 'none' when measurements or references are recorded"
            )

        fmeas_valid_count = 0
        for m_idx, m_raw in enumerate(raw_fmeas):
            _validate_measurement(
                m_raw,
                f"{ffield}.measurements[{m_idx}]",
                require_measured_provenance=True,
                forbid_benchmark_or_sim=True,
            )
            fmeas_valid_count += 1

        ffails = _validate_failures(
            fobj.get("failures"),
            f"{ffield}.failures",
            require_non_empty=(fstatus == "failed"),
        )
        has_open_crit_fn = any(
            f["severity"] == "critical" and f["mitigation_status"] != "verified_mitigated"
            for f in ffails
        )
        frev = _validate_reviewer(
            fobj.get("reviewer"),
            f"{ffield}.reviewer",
            entry_status=fstatus,
            has_measured_evidence=(fmeas_valid_count > 0),
        )
        if fstatus == "unmeasured" and frev["status"] != "pending_owner_review":
            raise TaskContractError(
                f"{ffield}.reviewer.status must be 'pending_owner_review' when protective function is 'unmeasured'"
            )
        _validate_notes(fobj.get("notes"), f"{ffield}.notes", max_len=2048)

        protective_status[fn_name] = fstatus
        if fstatus != "bench_measured" or fmeas_valid_count == 0:
            all_protective_complete = False
            missing_blockers.append(f"protective:{fn_name}:{fstatus}")
        else:
            if frev["status"] != "approved_bench_evidence":
                all_protective_complete = False
                missing_blockers.append(f"protective:{fn_name}:reviewer_{frev['status']}")
            if has_open_crit_fn:
                all_protective_complete = False
                missing_blockers.append(f"protective:{fn_name}:open_critical_failure")

    missing_blockers.append("site_gates:BG-001..BG-015:UNRESOLVED")

    stage2_complete = bool(
        len(unmeasured_categories) == 0
        and all_protective_complete
        and not any(b.endswith(":open_critical_failure") for b in missing_blockers)
    )

    return {
        "ledger_id": ledger_id,
        "robot_id": robot_id,
        "stage": EXPECTED_STAGE,
        "updated_at": updated_at,
        "category_counts": category_counts,
        "measured_categories": measured_categories,
        "unmeasured_categories": unmeasured_categories,
        "protective_functions_status": protective_status,
        "stage2_evidence_complete": stage2_complete,
        "blocker_count": len(missing_blockers),
        "missing_blockers": missing_blockers,
    }


def _audit_one_ledger(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise TaskContractError(f"subsystem evidence file must not be a symlink: {path.name}")
    if not path.is_file():
        raise TaskContractError(f"subsystem evidence file not found: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read {path}: {exc}") from exc
    if len(raw) > MAX_LEDGER_BYTES:
        raise TaskContractError(
            f"{path.name}: exceeds {MAX_LEDGER_BYTES} byte limit ({len(raw)} bytes)"
        )
    if b"\x00" in raw:
        raise TaskContractError(f"{path.name}: contains raw NUL byte")
    doc = loads_strict(raw, path.name, TaskContractError)
    summary = validate_subsystem_evidence_doc(doc, raw_bytes=raw)
    return {
        "file": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        **summary,
    }


def audit_subsystem_evidence(targets: str | Path | list[str | Path] | tuple[str | Path, ...]) -> dict[str, Any]:
    """Audit one or more Stage 2 subsystem evidence ledger JSON files fail-closed."""
    if isinstance(targets, (str, Path)):
        paths = [Path(targets)]
    else:
        paths = [Path(t) for t in targets]
    if not paths:
        raise TaskContractError("at least one subsystem evidence ledger path is required")

    expanded: list[Path] = []
    for p in paths:
        if p.is_dir():
            dir_files = sorted(
                item for item in p.iterdir()
                if item.is_file() and item.suffix == ".json"
            )
            if not dir_files:
                raise TaskContractError(f"no subsystem evidence JSON files found in {p}")
            expanded.extend(dir_files)
        else:
            expanded.append(p)

    records: list[dict[str, Any]] = []
    seen_ledger_ids: set[str] = set()
    for lpath in expanded:
        try:
            rec = _audit_one_ledger(lpath)
        except TaskContractError as exc:
            raise TaskContractError(f"{lpath.name}: {exc}") from exc
        lid = rec["ledger_id"]
        if lid in seen_ledger_ids:
            raise TaskContractError(f"{lpath.name}: duplicate ledger_id {lid!r}")
        seen_ledger_ids.add(lid)
        records.append(rec)

    all_complete = all(bool(rec["stage2_evidence_complete"]) for rec in records)
    return {
        "schema": AUDIT_SCHEMA,
        "status": "verified_stage2_complete" if all_complete else "verified_incomplete_stage2",
        "checked_count": len(records),
        "stage2_evidence_complete": all_complete,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "human_review_required": True,
        "gates_unresolved": True,
        "unresolved_gate_ids": list(EXPECTED_BUNKER_GATE_IDS),
        "ledgers": records,
    }
