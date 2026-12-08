"""Strict validator for settlement-sim/contribution/1 intake bundles."""

from __future__ import annotations

from datetime import datetime
import hashlib
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

from .custody import FORBIDDEN_TRUE_FLAGS as CUSTODY_FORBIDDEN_TRUE_FLAGS
from .strict_json import loads_strict
from .task import TaskContractError, _object, _text

CONTRIBUTION_SCHEMA = "settlement-sim/contribution/1"
AUDIT_SCHEMA = "humanoid-robotics/settlement-intake-audit/1"
MAX_CONTRIBUTION_BYTES = 1_048_576  # 1 MiB

CONTRIBUTION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,95}$")
CREATED_AT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
ZERO_SHA40 = "0" * 40

ALLOWED_AUTHOR_MODES = frozenset(("single_user", "external_contributor"))
ALLOWED_DIRECTIONS = frozenset(("benchmark_run", "covering_trade", "policy_direction", "fleet_dispatch"))
ALLOWED_BENCHMARK_IDS = frozenset((
    "locomotion_benchmark",
    "dexterous_manipulation",
    "thermal_wear_stress",
    "vascular_skin_flex",
))
ALLOWED_COVERINGS = frozenset((
    "none",
    "legacy_printed_shell",
    "printed_polymer",
    "printed_metal",
    "bioprinted_skin",
))
ALLOWED_ARCHETYPES = frozenset(("standard_anthro", "compact_lab", "heavy_utility"))

REQUIRED_TOP_LEVEL_KEYS = frozenset((
    "schema",
    "contribution_id",
    "created_at",
    "save_id",
    "sim_sha",
    "repo_sha",
    "author",
    "direction",
    "metrics",
    "notes",
    "simulation_only",
    "physical_operation_authorized",
    "manufacturing_release",
    "human_review_required",
))

PROTOTYPE_POLLUTION_KEYS = frozenset(("__proto__", "constructor", "prototype"))
WINDOWS_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)

FORBIDDEN_TRUE_FLAGS = frozenset(CUSTODY_FORBIDDEN_TRUE_FLAGS) | frozenset((
    "biological_material_present",
    "claimsTissueViability",
    "claims_tissue_viability",
    "claimsPrintability",
    "claims_printability",
    "robot_actuation_authorized",
    "humanInterventionAuthorized",
    "clinical_or_surgical_release",
    "clinical_or_therapeutic_authorized",
    "clinical_or_cosmetic_intervention_authorized",
    "physical_or_clinical_authorization",
    "physical_operation_allowed",
    "resolves_human_gate",
    "guide_rna_sequences_included",
    "authorizing",
    "trial_phase_upgraded",
    "approval_upgraded",
    "clinic_pricing_claim",
    "missing_strata_coerced_to_zero",
    "coerced_unknown_denominator_to_zero",
    "pooled_across_scenarios",
))

RAW_SAVE_BLOCK_KEYS = frozenset((
    "economy",
    "weather",
    "save_slots",
    "world_state",
    "buildings",
    "agents",
    "inventory",
    "autosave",
    "fleet",
    "colonists",
    "crops",
    "hydroponics",
    "hazards",
    "bioprinted_skin_batches",
    "fabricated_coverings_history",
    "covering_inventory",
    "fabricated_coverings_total",
    "grid",
    "structures",
))
RAW_SAVE_TOP_KEYS = RAW_SAVE_BLOCK_KEYS | frozenset(("robots",))

FORBIDDEN_HOST_PATH_RE = re.compile(
    "|".join(
        (
            "/work" + "space/",
            "/ho" + "me/",
            "/Us" + "ers/",
            r"[A-Za-z]:\\",
        )
    )
)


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


def _is_reserved_contribution_id(cid: str) -> bool:
    low = cid.strip().lower()
    return (
        not low
        or low in ("schema", "readme")
        or low.startswith(("schema.", "schema_", "example_", "readme."))
    )


def _scan_recursive(node: Any, path: str) -> None:
    if isinstance(node, dict):
        for key, val in node.items():
            if not isinstance(key, str):
                raise TaskContractError(f"JSON object key must be a string at {path}")
            if key.lower() in PROTOTYPE_POLLUTION_KEYS:
                raise TaskContractError(f"forbidden prototype-pollution key at {path}.{key}")
            if _has_disallowed_control(key, allow_newline=False):
                raise TaskContractError(f"disallowed control character in key at {path}.{key}")
            if FORBIDDEN_HOST_PATH_RE.search(key):
                raise TaskContractError(f"forbidden host path in key at {path}.{key}")
            if key in RAW_SAVE_BLOCK_KEYS or (key == "robots" and isinstance(val, dict)):
                raise TaskContractError(f"raw save-state block key {key!r} forbidden at {path}.{key}")
            if key in FORBIDDEN_TRUE_FLAGS and val is True:
                raise TaskContractError(f"forbidden true flag at {path}.{key}")
            if key == "schema" and isinstance(val, str) and val.startswith("living-settlement-sim/save/"):
                raise TaskContractError(f"raw save schema forbidden at {path}.{key}")
            _scan_recursive(val, f"{path}.{key}")
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _scan_recursive(item, f"{path}[{idx}]")
    elif isinstance(node, float):
        if not math.isfinite(node):
            raise TaskContractError(f"non-finite number at {path}")
    elif isinstance(node, str):
        allow_nl = path == "$.notes"
        if _has_disallowed_control(node, allow_newline=allow_nl):
            raise TaskContractError(f"disallowed control character in string at {path}")
        if FORBIDDEN_HOST_PATH_RE.search(node):
            raise TaskContractError(f"forbidden host path in string at {path}")


def _validate_run_or_metric_tags(obj: dict[str, Any], path: str) -> None:
    for id_key in ("benchmark_id", "experiment_id"):
        if id_key in obj and obj[id_key] is not None:
            val = obj[id_key]
            if not isinstance(val, str) or val not in ALLOWED_BENCHMARK_IDS:
                raise TaskContractError(
                    f"{path}.{id_key} must be one of {sorted(ALLOWED_BENCHMARK_IDS)!r}"
                )
    if "covering" in obj and obj["covering"] is not None:
        cov = obj["covering"]
        if not isinstance(cov, str) or cov not in ALLOWED_COVERINGS:
            raise TaskContractError(
                f"{path}.covering must be one of {sorted(ALLOWED_COVERINGS)!r}"
            )
    if "archetype" in obj and obj["archetype"] is not None:
        arch = obj["archetype"]
        if not isinstance(arch, str) or arch not in ALLOWED_ARCHETYPES:
            raise TaskContractError(
                f"{path}.archetype must be one of {sorted(ALLOWED_ARCHETYPES)!r}"
            )


def _validate_sha40(value: Any, field: str) -> str:
    text = _text(value, field)
    if not GIT_SHA40_RE.fullmatch(text) or text == ZERO_SHA40:
        raise TaskContractError(f"{field} must be a non-zero 40-char lowercase hex git SHA")
    return text


def validate_contribution_doc(doc: Any, *, raw_bytes: bytes | None = None) -> dict[str, Any]:
    """Validate a parsed ``settlement-sim/contribution/1`` document fail-closed."""
    if raw_bytes is not None:
        if len(raw_bytes) > MAX_CONTRIBUTION_BYTES:
            raise TaskContractError(
                f"contribution exceeds {MAX_CONTRIBUTION_BYTES} byte limit ({len(raw_bytes)} bytes)"
            )
        if b"\x00" in raw_bytes:
            raise TaskContractError("contribution contains raw NUL byte")
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TaskContractError(f"contribution is not valid UTF-8: {exc}") from exc
        if FORBIDDEN_HOST_PATH_RE.search(raw_text):
            raise TaskContractError("contribution contains forbidden host path")

    doc = _object(doc, "contribution")

    raw_schema = doc.get("schema")
    if isinstance(raw_schema, str) and raw_schema.startswith("living-settlement-sim/save/"):
        raise TaskContractError("raw living-settlement-sim/save/* payloads are rejected")
    if any(k in doc for k in RAW_SAVE_TOP_KEYS):
        raise TaskContractError("raw save-state blocks are rejected from settlement intake")

    _scan_recursive(doc, "$")

    if raw_schema != CONTRIBUTION_SCHEMA:
        raise TaskContractError(f"schema must be {CONTRIBUTION_SCHEMA!r}")

    missing = sorted(REQUIRED_TOP_LEVEL_KEYS - set(doc.keys()))
    if missing:
        raise TaskContractError(f"missing required top-level keys: {', '.join(missing)}")
    extra = sorted(set(doc.keys()) - REQUIRED_TOP_LEVEL_KEYS)
    if extra:
        raise TaskContractError(f"unexpected top-level keys: {', '.join(extra)}")

    contribution_id = _text(doc.get("contribution_id"), "contribution_id")
    if ".." in contribution_id:
        raise TaskContractError("contribution_id must not contain '..'")
    if not CONTRIBUTION_ID_RE.fullmatch(contribution_id):
        raise TaskContractError("contribution_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{2,95}$")
    if (
        contribution_id.lower() in PROTOTYPE_POLLUTION_KEYS
        or contribution_id.split(".", 1)[0].upper() in WINDOWS_RESERVED_STEMS
        or _is_reserved_contribution_id(contribution_id)
    ):
        raise TaskContractError("contribution_id must not use a reserved or forbidden stem")

    created_at = _text(doc.get("created_at"), "created_at")
    if not CREATED_AT_RE.fullmatch(created_at):
        raise TaskContractError("created_at must be ISO-8601 UTC YYYY-MM-DDTHH:MM:SSZ")
    try:
        datetime.strptime(created_at, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise TaskContractError(f"created_at is not a valid UTC timestamp: {exc}") from exc

    save_id = _text(doc.get("save_id"), "save_id")
    if len(save_id) > 128 or not _is_ascii_printable(save_id):
        raise TaskContractError("save_id must be <= 128 printable ASCII chars")

    _validate_sha40(doc.get("sim_sha"), "sim_sha")
    _validate_sha40(doc.get("repo_sha"), "repo_sha")

    author = _object(doc.get("author"), "author")
    if set(author.keys()) != {"handle", "mode"}:
        raise TaskContractError("author must contain exactly 'handle' and 'mode'")
    handle = _text(author.get("handle"), "author.handle")
    if len(handle) > 128 or not _is_ascii_printable(handle):
        raise TaskContractError("author.handle must be <= 128 printable ASCII chars")
    mode = _text(author.get("mode"), "author.mode")
    if mode not in ALLOWED_AUTHOR_MODES:
        raise TaskContractError(f"author.mode must be one of {sorted(ALLOWED_AUTHOR_MODES)!r}")

    direction = doc.get("direction")
    if isinstance(direction, str):
        if direction not in ALLOWED_DIRECTIONS:
            raise TaskContractError(f"direction string must be one of {sorted(ALLOWED_DIRECTIONS)!r}")
    elif isinstance(direction, dict):
        if not direction:
            raise TaskContractError("direction object must not be empty")
    else:
        raise TaskContractError("direction must be a recognized string or non-empty object")

    metrics = _object(doc.get("metrics"), "metrics")
    if not metrics:
        raise TaskContractError("metrics must be a non-empty object")
    _validate_run_or_metric_tags(metrics, "metrics")
    if "runs" in metrics:
        runs = metrics["runs"]
        if not isinstance(runs, list):
            raise TaskContractError("metrics.runs must be a list")
        for idx, run in enumerate(runs):
            run_obj = _object(run, f"metrics.runs[{idx}]")
            _validate_run_or_metric_tags(run_obj, f"metrics.runs[{idx}]")

    notes = doc.get("notes")
    if not isinstance(notes, str):
        raise TaskContractError("notes must be a string")
    if len(notes) > 4096:
        raise TaskContractError("notes must be <= 4096 chars")
    if _has_disallowed_control(notes, allow_newline=True):
        raise TaskContractError("notes contains disallowed control character")

    if doc.get("simulation_only") is not True:
        raise TaskContractError("simulation_only must be boolean true")
    if doc.get("physical_operation_authorized") is not False:
        raise TaskContractError("physical_operation_authorized must be boolean false")
    if doc.get("manufacturing_release") is not False:
        raise TaskContractError("manufacturing_release must be boolean false")
    if doc.get("human_review_required") is not True:
        raise TaskContractError("human_review_required must be boolean true")

    return doc


def _audit_one_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TaskContractError(f"cannot read {path}: {exc}") from exc
    if len(raw) > MAX_CONTRIBUTION_BYTES:
        raise TaskContractError(
            f"{path.name}: exceeds {MAX_CONTRIBUTION_BYTES} byte limit ({len(raw)} bytes)"
        )
    if b"\x00" in raw:
        raise TaskContractError(f"{path.name}: contains raw NUL byte")
    doc = loads_strict(raw, path.name, TaskContractError)
    validated = validate_contribution_doc(doc, raw_bytes=raw)
    return {
        "file": path.name,
        "contribution_id": validated["contribution_id"],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "sim_sha": validated["sim_sha"],
        "repo_sha": validated["repo_sha"],
        "direction": validated["direction"] if isinstance(validated["direction"], str) else "custom_object",
    }


def audit_settlement_run(target: str | Path, *, allow_empty_dir: bool = False) -> dict[str, Any]:
    """Validate a contribution JSON file or all contribution JSONs in a directory."""
    path = Path(target)
    if not path.exists():
        raise TaskContractError(f"settlement intake path not found: {target}")

    records: list[dict[str, Any]] = []
    if path.is_file():
        records.append(_audit_one_file(path))
    elif path.is_dir():
        schema_file = path / "schema.contribution-v1.json"
        if schema_file.is_file():
            raw_schema = schema_file.read_bytes()
            if FORBIDDEN_HOST_PATH_RE.search(raw_schema.decode("utf-8", errors="strict")):
                raise TaskContractError("schema.contribution-v1.json contains forbidden host path")
            loads_strict(raw_schema, "schema.contribution-v1.json", TaskContractError)

        contrib_files = sorted(
            p for p in path.iterdir()
            if p.is_file() and p.suffix == ".json" and not p.name.startswith("schema.")
        )
        if not contrib_files:
            if not allow_empty_dir:
                raise TaskContractError(f"no contribution JSON files found in {path}")
            return {
                "schema": AUDIT_SCHEMA,
                "status": "verified_empty",
                "checked_count": 0,
                "contributions": [],
                "simulation_only": True,
                "physical_operation_authorized": False,
                "manufacturing_release": False,
            }
        seen_ids: set[str] = set()
        for cpath in contrib_files:
            try:
                rec = _audit_one_file(cpath)
            except TaskContractError as exc:
                raise TaskContractError(f"{cpath.name}: {exc}") from exc
            cid = rec["contribution_id"]
            if cid in seen_ids:
                raise TaskContractError(f"{cpath.name}: duplicate contribution_id {cid!r}")
            seen_ids.add(cid)
            records.append(rec)
    else:
        raise TaskContractError(f"unsupported settlement intake target: {target}")

    return {
        "schema": AUDIT_SCHEMA,
        "status": "verified",
        "checked_count": len(records),
        "contributions": records,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
    }
