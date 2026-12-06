"""Strict validator for Anthro-01 profile, M8/M9 covering specs, and fleet archetypes."""

from __future__ import annotations

import math
from pathlib import Path, PurePosixPath
import re
from typing import Any

from .strict_json import load_strict
from .task import TaskContractError, _object, _text

AUDIT_SCHEMA = "humanoid-robotics/anthro-specs-audit/1"
COVERING_SPECS_SCHEMA = "humanoid-robotics/covering-specs/1"
ARCHETYPE_SPECS_SCHEMA = "humanoid-robotics/fleet-archetypes/1"

EXPECTED_COVERINGS = (
    "none",
    "legacy_printed_shell",
    "printed_polymer",
    "printed_metal",
    "bioprinted_skin",
)

EXPECTED_ARCHETYPES = (
    "standard_anthro",
    "compact_lab",
    "heavy_utility",
)

EXPECTED_STARTER_PART_SLOTS = (
    "chassis",
    "arm",
    "gripper",
    "battery_pack",
    "sensor_head",
    "tool_mount",
)

EXPECTED_HAIR_PIGMENTS = (
    "obsidian_black",
    "chestnut_brown",
    "auburn_copper",
    "golden_blonde",
    "silver_platinum",
)

EXPECTED_IRIS_PIGMENTS = (
    "cyan_sensor",
    "amber_hazel",
    "emerald_green",
    "sapphire_blue",
    "warm_brown",
)

PROTOTYPE_POLLUTION_KEYS = frozenset(("__proto__", "constructor", "prototype"))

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


def _check_ascii_and_paths(path: Path, field: str) -> None:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise TaskContractError(f"cannot read {field} as UTF-8: {exc}") from exc
    if not raw_text.isascii():
        raise TaskContractError(f"{field} must be pure ASCII")
    match = FORBIDDEN_HOST_PATH_RE.search(raw_text)
    if match:
        raise TaskContractError(f"{field} contains forbidden host path token: {match.group(0)!r}")


def _scan_unsafe_keys_and_numbers(node: Any, path: str) -> None:
    if isinstance(node, dict):
        for key, val in node.items():
            if key in PROTOTYPE_POLLUTION_KEYS:
                raise TaskContractError(f"forbidden prototype-pollution key at {path}.{key}")
            if isinstance(key, str) and FORBIDDEN_HOST_PATH_RE.search(key):
                raise TaskContractError(f"forbidden host path in key at {path}.{key}")
            _scan_unsafe_keys_and_numbers(val, f"{path}.{key}")
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _scan_unsafe_keys_and_numbers(item, f"{path}[{idx}]")
    elif isinstance(node, float):
        if not math.isfinite(node):
            raise TaskContractError(f"non-finite number at {path}")
    elif isinstance(node, str):
        if "\x00" in node:
            raise TaskContractError(f"NUL byte at {path}")
        if FORBIDDEN_HOST_PATH_RE.search(node):
            raise TaskContractError(f"forbidden host path in string at {path}")


def _finite_float(value: Any, field: str, *, minimum: float | None = None, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TaskContractError(f"{field} must be numeric")
    out = float(value)
    if not math.isfinite(out):
        raise TaskContractError(f"{field} must be finite")
    if strictly_positive and out <= 0.0:
        raise TaskContractError(f"{field} must be > 0")
    if minimum is not None and out < minimum:
        raise TaskContractError(f"{field} must be >= {minimum}")
    return out


def _exact_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TaskContractError(f"{field} must be an integer")
    return value


def _require_bool(value: Any, expected: bool, field: str) -> None:
    if value is not expected:
        raise TaskContractError(f"{field} must be {str(expected).lower()}")


def _safe_rel_path(root: Path, rel_str: str, field: str) -> Path:
    rel_text = _text(rel_str, field)
    if "\\" in rel_text or rel_text.startswith("/"):
        raise TaskContractError(f"{field} must be a relative POSIX path")
    posix = PurePosixPath(rel_text)
    if posix.is_absolute() or not posix.parts or ".." in posix.parts:
        raise TaskContractError(f"{field} must stay within repository root")
    root_resolved = root.resolve()
    target = root_resolved.joinpath(*posix.parts)
    if target.is_symlink():
        raise TaskContractError(f"{field} cannot be a symlink")
    target_resolved = target.resolve()
    if not target_resolved.is_relative_to(root_resolved):
        raise TaskContractError(f"{field} escapes repository root")
    if not target_resolved.is_file():
        raise TaskContractError(f"{field} missing file: {rel_text}")
    return target_resolved


def validate_covering_specs(doc: Any) -> dict[str, Any]:
    """Validate an Anthro-01 M8/M9 covering-specs document fail-closed."""
    doc = _object(doc, "covering specs")
    _scan_unsafe_keys_and_numbers(doc, "$")

    if doc.get("schema") != COVERING_SPECS_SCHEMA:
        raise TaskContractError(f"coverings schema must be {COVERING_SPECS_SCHEMA!r}")
    _require_bool(doc.get("simulation_only"), True, "coverings.simulation_only")
    _require_bool(doc.get("physical_operation_authorized"), False, "coverings.physical_operation_authorized")
    _require_bool(doc.get("manufacturing_release"), False, "coverings.manufacturing_release")
    _require_bool(doc.get("hands_unobscured"), True, "coverings.hands_unobscured")

    if doc.get("default_covering") != "none":
        raise TaskContractError("coverings.default_covering must be 'none'")

    coverings = _object(doc.get("coverings"), "coverings.coverings")
    if set(coverings.keys()) != set(EXPECTED_COVERINGS):
        raise TaskContractError(
            f"coverings keys must match {list(EXPECTED_COVERINGS)!r}, got {sorted(coverings.keys())!r}"
        )

    for cov_name in EXPECTED_COVERINGS:
        field = f"coverings.{cov_name}"
        spec = _object(coverings.get(cov_name), field)
        _require_bool(spec.get("hands_unobscured"), True, f"{field}.hands_unobscured")
        _text(spec.get("source"), f"{field}.source")

        for nonneg_key in ("cost_usd", "energy_kwh", "added_mass_kg", "passive_heal_pct_per_h"):
            _finite_float(spec.get(nonneg_key), f"{field}.{nonneg_key}", minimum=0.0)

        for pos_key in (
            "wear_mult",
            "speed_mult",
            "maintenance_bonus",
            "fab_bonus",
            "bio_bonus",
            "crop_bonus",
            "animal_bonus",
            "telemetry_bonus",
            "thermal_dissipation_mult",
            "flex_stiffness_ratio",
        ):
            _finite_float(spec.get(pos_key), f"{field}.{pos_key}", strictly_positive=True)

        heat_delta = _finite_float(spec.get("heat_delta_c"), f"{field}.heat_delta_c")
        if heat_delta < -50.0 or heat_delta > 50.0:
            raise TaskContractError(f"{field}.heat_delta_c out of plausible range [-50, 50]")

        if "specialization_wear_mult" in spec:
            _finite_float(
                spec.get("specialization_wear_mult"),
                f"{field}.specialization_wear_mult",
                strictly_positive=True,
            )

        if cov_name == "bioprinted_skin":
            _finite_float(spec.get("passive_heal_pct_per_h"), f"{field}.passive_heal_pct_per_h", strictly_positive=True)
            v_iface = _object(spec.get("vascular_interface"), f"{field}.vascular_interface")
            if _exact_int(v_iface.get("arterial_vessels"), f"{field}.vascular_interface.arterial_vessels") != 10:
                raise TaskContractError(f"{field}.vascular_interface.arterial_vessels must be 10")
            if _exact_int(v_iface.get("venous_vessels"), f"{field}.vascular_interface.venous_vessels") != 10:
                raise TaskContractError(f"{field}.vascular_interface.venous_vessels must be 10")
            _require_bool(
                v_iface.get("strictly_inside_dermal_envelope"),
                True,
                f"{field}.vascular_interface.strictly_inside_dermal_envelope",
            )

            bounds = _object(v_iface.get("skin_metrics_bounds"), f"{field}.vascular_interface.skin_metrics_bounds")
            expected_bounds = {
                "vascular_perfusion_pct": (50.0, 100.0),
                "cell_viability_pct": (60.0, 100.0),
                "hair_follicle_density_per_cm2": (40.0, 180.0),
            }
            for metric_name, (exp_lo, exp_hi) in expected_bounds.items():
                pair = bounds.get(metric_name)
                if not isinstance(pair, list) or len(pair) != 2:
                    raise TaskContractError(f"{field}.vascular_interface.skin_metrics_bounds.{metric_name} must be [min, max]")
                lo = _finite_float(pair[0], f"{metric_name}[0]")
                hi = _finite_float(pair[1], f"{metric_name}[1]")
                if lo != exp_lo or hi != exp_hi:
                    raise TaskContractError(
                        f"{field}.vascular_interface.skin_metrics_bounds.{metric_name} must be [{exp_lo}, {exp_hi}]"
                    )

            hair = _object(v_iface.get("anagen_hair"), f"{field}.vascular_interface.anagen_hair")
            hair_valid = hair.get("valid_pigments")
            if not isinstance(hair_valid, list) or not hair_valid or not all(
                isinstance(p, str) and p.strip() for p in hair_valid
            ):
                raise TaskContractError(f"{field}.vascular_interface.anagen_hair.valid_pigments must be a non-empty list")
            if set(hair_valid) != set(EXPECTED_HAIR_PIGMENTS):
                raise TaskContractError(
                    f"{field}.vascular_interface.anagen_hair.valid_pigments must match {list(EXPECTED_HAIR_PIGMENTS)!r}"
                )
            hair_default = _text(hair.get("default_pigment"), f"{field}.vascular_interface.anagen_hair.default_pigment")
            if hair_default not in hair_valid:
                raise TaskContractError("anagen_hair.default_pigment must be in valid_pigments")
            _finite_float(hair.get("scalp_mass_kg"), f"{field}.vascular_interface.anagen_hair.scalp_mass_kg", minimum=0.0)
            _finite_float(
                hair.get("thermal_insulation_delta_c"),
                f"{field}.vascular_interface.anagen_hair.thermal_insulation_delta_c",
            )

            iris = _object(v_iface.get("iris_pigment"), f"{field}.vascular_interface.iris_pigment")
            iris_valid = iris.get("valid_pigments")
            if not isinstance(iris_valid, list) or not iris_valid or not all(
                isinstance(p, str) and p.strip() for p in iris_valid
            ):
                raise TaskContractError(f"{field}.vascular_interface.iris_pigment.valid_pigments must be a non-empty list")
            if set(iris_valid) != set(EXPECTED_IRIS_PIGMENTS):
                raise TaskContractError(
                    f"{field}.vascular_interface.iris_pigment.valid_pigments must match {list(EXPECTED_IRIS_PIGMENTS)!r}"
                )
            iris_default = _text(iris.get("default_pigment"), f"{field}.vascular_interface.iris_pigment.default_pigment")
            if iris_default not in iris_valid:
                raise TaskContractError("iris_pigment.default_pigment must be in valid_pigments")
            if iris.get("reversible_pharmacological_credit") != "reversible-iris-color-change":
                raise TaskContractError(
                    "iris_pigment.reversible_pharmacological_credit must be 'reversible-iris-color-change'"
                )

    return doc


def validate_archetype_specs(doc: Any) -> dict[str, Any]:
    """Validate an Anthro-01 fleet-archetypes document fail-closed."""
    doc = _object(doc, "archetype specs")
    _scan_unsafe_keys_and_numbers(doc, "$")

    if doc.get("schema") != ARCHETYPE_SPECS_SCHEMA:
        raise TaskContractError(f"archetypes schema must be {ARCHETYPE_SPECS_SCHEMA!r}")
    _require_bool(doc.get("simulation_only"), True, "archetypes.simulation_only")
    _require_bool(doc.get("physical_operation_authorized"), False, "archetypes.physical_operation_authorized")
    _require_bool(doc.get("manufacturing_release"), False, "archetypes.manufacturing_release")

    if doc.get("default_archetype") != "standard_anthro":
        raise TaskContractError("archetypes.default_archetype must be 'standard_anthro'")

    archetypes = _object(doc.get("archetypes"), "archetypes.archetypes")
    if set(archetypes.keys()) != set(EXPECTED_ARCHETYPES):
        raise TaskContractError(
            f"archetypes keys must match {list(EXPECTED_ARCHETYPES)!r}, got {sorted(archetypes.keys())!r}"
        )

    for arch_name in EXPECTED_ARCHETYPES:
        field = f"archetypes.{arch_name}"
        spec = _object(archetypes.get(arch_name), field)
        _text(spec.get("label"), f"{field}.label")
        parts = _object(spec.get("starter_parts"), f"{field}.starter_parts")
        if set(parts.keys()) != set(EXPECTED_STARTER_PART_SLOTS):
            raise TaskContractError(
                f"{field}.starter_parts must define exact slots {list(EXPECTED_STARTER_PART_SLOTS)!r}"
            )
        for slot in EXPECTED_STARTER_PART_SLOTS:
            _text(parts.get(slot), f"{field}.starter_parts.{slot}")

        for pos_key in (
            "base_speed_mps",
            "speed_mult",
            "heat_factor",
            "payload_class_kg",
            "dexterity_base_cycle_s",
        ):
            _finite_float(spec.get(pos_key), f"{field}.{pos_key}", strictly_positive=True)

    return doc


def audit_anthro_specs(profile_path: str | Path, *, repo_root: str | Path | None = None) -> dict[str, Any]:
    """Validate Anthro-01 profile.json alongside coverings.json and archetypes.json."""
    profile_p = Path(profile_path)
    if not profile_p.is_file():
        raise TaskContractError(f"profile file not found: {profile_path}")

    _check_ascii_and_paths(profile_p, "profile.json")
    profile, profile_sha = load_strict(profile_p, "profile.json", TaskContractError)
    profile = _object(profile, "profile")
    _scan_unsafe_keys_and_numbers(profile, "$")

    if profile.get("schema") != "humanoid-robotics/robot-profile/1":
        raise TaskContractError("profile.schema must be 'humanoid-robotics/robot-profile/1'")
    if profile.get("id") != "anthro-01":
        raise TaskContractError("profile.id must be 'anthro-01'")
    if profile.get("stage") != "digital_concept":
        raise TaskContractError("profile.stage must be 'digital_concept'")

    boundaries = _object(profile.get("boundaries"), "profile.boundaries")
    _require_bool(boundaries.get("simulation_only"), True, "profile.boundaries.simulation_only")
    _require_bool(
        boundaries.get("physical_operation_authorized"),
        False,
        "profile.boundaries.physical_operation_authorized",
    )
    _require_bool(boundaries.get("manufacturing_release"), False, "profile.boundaries.manufacturing_release")
    _require_bool(boundaries.get("human_review_required"), True, "profile.boundaries.human_review_required")
    _require_bool(boundaries.get("gates_unresolved"), True, "profile.boundaries.gates_unresolved")

    if profile.get("covering_default") != "none":
        raise TaskContractError("profile.covering_default must be 'none'")
    if profile.get("available_coverings") != list(EXPECTED_COVERINGS):
        raise TaskContractError(f"profile.available_coverings must equal {list(EXPECTED_COVERINGS)!r}")
    if profile.get("available_archetypes") != list(EXPECTED_ARCHETYPES):
        raise TaskContractError(f"profile.available_archetypes must equal {list(EXPECTED_ARCHETYPES)!r}")
    _require_bool(
        profile.get("hands_unobscured_across_coverings"),
        True,
        "profile.hands_unobscured_across_coverings",
    )

    if repo_root is not None:
        base_root = Path(repo_root).resolve()
    else:
        resolved_profile = profile_p.resolve()
        if (
            len(resolved_profile.parents) >= 3
            and resolved_profile.parent.name == "anthro-01"
            and resolved_profile.parent.parent.name == "robots"
        ):
            base_root = resolved_profile.parents[2]
        else:
            base_root = resolved_profile.parent

    covering_rel = _text(profile.get("covering_specs_file"), "profile.covering_specs_file")
    archetypes_rel = _text(profile.get("archetypes_file"), "profile.archetypes_file")

    coverings_p = _safe_rel_path(base_root, covering_rel, "profile.covering_specs_file")
    archetypes_p = _safe_rel_path(base_root, archetypes_rel, "profile.archetypes_file")

    _check_ascii_and_paths(coverings_p, "coverings.json")
    _check_ascii_and_paths(archetypes_p, "archetypes.json")

    coverings_raw, coverings_sha = load_strict(coverings_p, "coverings.json", TaskContractError)
    archetypes_raw, archetypes_sha = load_strict(archetypes_p, "archetypes.json", TaskContractError)

    coverings_doc = validate_covering_specs(coverings_raw)
    archetypes_doc = validate_archetype_specs(archetypes_raw)

    if list(coverings_doc["coverings"].keys()) != sorted(profile["available_coverings"]) and set(
        coverings_doc["coverings"].keys()
    ) != set(profile["available_coverings"]):
        raise TaskContractError("coverings.json keys do not match profile.available_coverings")
    if set(archetypes_doc["archetypes"].keys()) != set(profile["available_archetypes"]):
        raise TaskContractError("archetypes.json keys do not match profile.available_archetypes")

    return {
        "schema": AUDIT_SCHEMA,
        "status": "verified",
        "robot_id": profile["id"],
        "profile_sha256": profile_sha,
        "coverings_sha256": coverings_sha,
        "archetypes_sha256": archetypes_sha,
        "covering_count": len(coverings_doc["coverings"]),
        "archetype_count": len(archetypes_doc["archetypes"]),
        "coverings": list(coverings_doc["coverings"].keys()),
        "archetypes": list(archetypes_doc["archetypes"].keys()),
        "hands_unobscured_across_coverings": True,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
    }
