"""Shared MuJoCo 4.1.0 setup, covering/archetype physics deltas, and JSON reporting."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

for _path in (str(SRC_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from humanoid_robotics.anthro_specs import (  # noqa: E402
    EXPECTED_ARCHETYPES,
    EXPECTED_COVERINGS,
    validate_archetype_specs,
    validate_covering_specs,
)
from humanoid_robotics.strict_json import load_strict  # noqa: E402
from humanoid_robotics.task import TaskContractError  # noqa: E402

RESULT_SCHEMA = "humanoid-robotics/benchmark-result/1"
SUITE_SCHEMA = "humanoid-robotics/benchmark-suite/1"
MATRIX_SCHEMA = "humanoid-robotics/benchmark-matrix/1"

FRAME_SKIP = 5
DEFAULT_SEED = 42
DEFAULT_COVERING = "none"
DEFAULT_ARCHETYPE = "standard_anthro"
DEFAULT_GRAVITY_G = 1.0
DEFAULT_STEPS = 100

ANTHRO_DIR = REPO_ROOT / "robots" / "anthro-01"
COVERINGS_PATH = ANTHRO_DIR / "coverings.json"
ARCHETYPES_PATH = ANTHRO_DIR / "archetypes.json"
PHYSICS_XML_PATH = ANTHRO_DIR / "model" / "anthro01_physics.xml"
RIG_MANIFEST_PATH = ANTHRO_DIR / "model" / "rig-manifest.json"

# Bilateral 5-finger and carpal bodies distal to wrist cuffs (ulna_r / ulna_l).
# Conformal coverings MUST stop at the wrist cuff and leave these unobscured.
HAND_AND_WRIST_BODIES: tuple[str, ...] = (
    "lunate_r",
    "scaphoid_r",
    "pisiform_r",
    "triquetrum_r",
    "capitate_r",
    "trapezium_r",
    "firstmc_r",
    "proximal_thumb_r",
    "distal_thumb_r",
    "trapezoid_r",
    "hamate_r",
    "secondmc_r",
    "2proxph_r",
    "midph2_r",
    "distph2_r",
    "thirdmc_r",
    "3proxph_r",
    "midph3_r",
    "distph3_r",
    "fourthmc_r",
    "4proxph_r",
    "midph4_r",
    "distph4_r",
    "fifthmc_r",
    "5proxph_r",
    "midph5_r",
    "distph5_r",
    "lunate_l",
    "scaphoid_l",
    "pisiform_l",
    "triquetrum_l",
    "capitate_l",
    "trapezium_l",
    "firstmc_l",
    "proximal_thumb_l",
    "distal_thumb_l",
    "trapezoid_l",
    "hamate_l",
    "secondmc_l",
    "2proxph_l",
    "midph2_l",
    "distph2_l",
    "thirdmc_l",
    "3proxph_l",
    "midph3_l",
    "distph3_l",
    "fourthmc_l",
    "4proxph_l",
    "midph4_l",
    "distph4_l",
    "fifthmc_l",
    "5proxph_l",
    "midph5_l",
    "distph5_l",
)

# Proximal bodies that carry conformal covering shell mass (stops at wrist cuff).
COVERING_ENVELOPE_BODIES: tuple[str, ...] = (
    "sacrum",
    "lumbar5",
    "lumbar4",
    "lumbar3",
    "lumbar2",
    "lumbar1",
    "torso",
    "neck",
    "head",
    "clavicle_r",
    "scapula_r",
    "humerus_r",
    "ulna_r",
    "radius_r",
    "clavicle_l",
    "scapula_l",
    "humerus_l",
    "ulna_l",
    "radius_l",
    "pelvis",
    "femur_r",
    "tibia_r",
    "talus_r",
    "calcn_r",
    "toes_r",
    "femur_l",
    "tibia_l",
    "talus_l",
    "calcn_l",
    "toes_l",
)

# Bilateral wrist and 5-finger joints left 100% unobscured across coverings.
HAND_AND_WRIST_JOINTS: tuple[str, ...] = (
    "deviation_r",
    "flexion_r",
    "cmc_flexion",
    "cmc_abduction",
    "mp_flexion_r",
    "ip_flexion_r",
    "mcp2_flexion_r",
    "mcp2_abduction_r",
    "pm2_flexion_r",
    "md2_flexion_r",
    "mcp3_flexion_r",
    "mcp3_abduction_r",
    "pm3_flexion_r",
    "md3_flexion",
    "mcp4_flexion_r",
    "mcp4_abduction_r",
    "pm4_flexion",
    "md4_flexion_r",
    "mcp5_flexion_r",
    "mcp5_abduction_r",
    "pm5_flexion_r",
    "md5_flexion_r",
    "deviation_l",
    "flexion_l",
    "cmc_flexion_l",
    "cmc_abduction_l",
    "mp_flexion_l",
    "ip_flexion_l",
    "mcp2_flexion_l",
    "mcp2_abduction_l",
    "pm2_flexion_l",
    "md2_flexion_l",
    "mcp3_flexion_l",
    "mcp3_abduction_l",
    "pm3_flexion_l",
    "md3_flexion_l",
    "mcp4_flexion_l",
    "mcp4_abduction_l",
    "pm4_flexion_l",
    "md4_flexion_l",
    "mcp5_flexion_l",
    "mcp5_abduction_l",
    "pm5_flexion_l",
    "md5_flexion_l",
)

# Bilateral 5-finger flexion joints actuated in dexterous_manipulation.
FINGER_FLEXION_JOINTS: tuple[str, ...] = (
    "mp_flexion_r",
    "mp_flexion_l",
    "mcp2_flexion_r",
    "mcp3_flexion_r",
    "mcp4_flexion_r",
    "mcp5_flexion_r",
    "mcp2_flexion_l",
    "mcp3_flexion_l",
    "mcp4_flexion_l",
    "mcp5_flexion_l",
    "pm2_flexion_r",
    "pm3_flexion_r",
    "pm4_flexion",
    "pm5_flexion_r",
    "pm2_flexion_l",
    "pm3_flexion_l",
    "pm4_flexion_l",
    "pm5_flexion_l",
)

WRIST_JOINTS: tuple[str, ...] = (
    "flexion_r",
    "flexion_l",
    "deviation_r",
    "deviation_l",
)


class _StrictLoadError(ValueError):
    pass


def validate_benchmark_params(
    *,
    seed: int,
    covering: str,
    archetype: str,
    gravity_g: float,
    steps: int,
) -> tuple[int, str, str, float, int]:
    """Validate and normalize benchmark parameters fail-closed."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be a positive integer >= 1, got {steps!r}")
    if isinstance(gravity_g, bool) or not isinstance(gravity_g, (int, float)):
        raise ValueError(f"gravity_g must be numeric, got {gravity_g!r}")
    grav = float(gravity_g)
    if not math.isfinite(grav) or grav < 0.0 or grav > 10.0:
        raise ValueError(f"gravity_g must be finite in [0.0, 10.0], got {gravity_g!r}")
    if not isinstance(covering, str) or covering not in EXPECTED_COVERINGS:
        raise ValueError(
            f"Unknown covering {covering!r}; expected one of {list(EXPECTED_COVERINGS)!r}"
        )
    if not isinstance(archetype, str) or archetype not in EXPECTED_ARCHETYPES:
        raise ValueError(
            f"Unknown archetype {archetype!r}; expected one of {list(EXPECTED_ARCHETYPES)!r}"
        )
    return int(seed), covering, archetype, grav, int(steps)


def load_covering_and_archetype(
    covering: str,
    archetype: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load and validate M8/M9 covering and archetype specifications."""
    try:
        cov_raw, _ = load_strict(COVERINGS_PATH, "coverings.json", _StrictLoadError)
        arch_raw, _ = load_strict(ARCHETYPES_PATH, "archetypes.json", _StrictLoadError)
        cov_doc = validate_covering_specs(cov_raw)
        arch_doc = validate_archetype_specs(arch_raw)
    except (TaskContractError, _StrictLoadError) as exc:
        raise ValueError(f"Invalid Anthro-01 spec configuration: {exc}") from exc

    if covering not in cov_doc["coverings"]:
        raise ValueError(f"Unknown covering {covering!r}")
    if archetype not in arch_doc["archetypes"]:
        raise ValueError(f"Unknown archetype {archetype!r}")
    return cov_doc["coverings"][covering], arch_doc["archetypes"][archetype], cov_doc, arch_doc


def make_rng(seed: int) -> Any:
    """Create a deterministic ``numpy.random.Generator(PCG64(seed))`` lazily."""
    from numpy.random import Generator, PCG64  # lazy optional import

    return Generator(PCG64(int(seed)))


def compute_physics_xml_sha256() -> str:
    """Return lowercase SHA-256 hex digest of ``anthro01_physics.xml``."""
    return hashlib.sha256(PHYSICS_XML_PATH.read_bytes()).hexdigest()


_BASELINE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def _get_baseline_reference(
    physics_xml_sha256: str,
    rig: dict[str, Any],
) -> dict[str, Any]:
    """Compile and cache baseline MjModel plus read-only reference arrays once."""
    cache_key = (str(PHYSICS_XML_PATH), physics_xml_sha256)
    cached = _BASELINE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    import mujoco  # lazy optional import
    import numpy as np  # lazy optional import

    baseline_model = mujoco.MjModel.from_xml_path(str(PHYSICS_XML_PATH))
    envelope_body_ids = np.array(
        [int(baseline_model.body(bname).id) for bname in COVERING_ENVELOPE_BODIES],
        dtype=np.intp,
    )
    head_body_id = int(baseline_model.body("head").id)
    hand_body_ids = np.array(
        [int(baseline_model.body(bname).id) for bname in HAND_AND_WRIST_BODIES],
        dtype=np.intp,
    )
    hand_dof_adrs = np.array(
        [int(baseline_model.joint(jname).dofadr[0]) for jname in HAND_AND_WRIST_JOINTS],
        dtype=np.intp,
    )
    hand_joint_set = set(HAND_AND_WRIST_JOINTS)
    non_hand_dof_adrs = np.array(
        [
            int(baseline_model.joint(str(jmeta["name"])).dofadr[0])
            for jmeta in rig["joints"]
            if jmeta["type"] != "free" and str(jmeta["name"]) not in hand_joint_set
        ],
        dtype=np.intp,
    )

    ref = {
        "baseline_model": baseline_model,
        "envelope_body_ids": envelope_body_ids,
        "envelope_base_masses": baseline_model.body_mass[envelope_body_ids].copy(),
        "head_body_id": head_body_id,
        "hand_body_ids": hand_body_ids,
        "hand_dof_adrs": hand_dof_adrs,
        "non_hand_dof_adrs": non_hand_dof_adrs,
        "hand_body_mass": baseline_model.body_mass[hand_body_ids].copy(),
        "hand_dof_damping": baseline_model.dof_damping[hand_dof_adrs].copy(),
        "tendon_stiffness": baseline_model.tendon_stiffness.copy(),
        "tendon_damping": baseline_model.tendon_damping.copy(),
        "tendon_length0": baseline_model.tendon_length0.copy(),
        "geom_contype": baseline_model.geom_contype.copy(),
        "geom_conaffinity": baseline_model.geom_conaffinity.copy(),
    }
    for value in ref.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    _BASELINE_CACHE[cache_key] = ref
    return ref


def prepare_anthro_simulation(
    *,
    covering: str,
    archetype: str,
    gravity_g: float,
) -> dict[str, Any]:
    """Load MuJoCo 4.1.0 model, set gravity, and apply covering/archetype deltas."""
    import mujoco  # lazy optional import
    import numpy as np  # lazy optional import

    from rl.reference_gait import load_rig_manifest  # lazy import

    cov_spec, arch_spec, cov_doc, arch_doc = load_covering_and_archetype(
        covering, archetype
    )
    rig = load_rig_manifest(RIG_MANIFEST_PATH)
    physics_xml_sha256 = compute_physics_xml_sha256()
    ref = _get_baseline_reference(physics_xml_sha256, rig)

    model = copy.copy(ref["baseline_model"])
    data = mujoco.MjData(model)

    model.opt.gravity[0] = 0.0
    model.opt.gravity[1] = 0.0
    model.opt.gravity[2] = -9.81 * float(gravity_g)

    # Distribute covering mass across proximal body envelope only (stops at wrist cuff).
    added_mass = float(cov_spec["added_mass_kg"])
    if added_mass > 0.0:
        env_ids = ref["envelope_body_ids"]
        base_masses = ref["envelope_base_masses"]
        total_env_mass = float(np.sum(base_masses))
        if total_env_mass > 0.0:
            new_masses = base_masses + added_mass * (base_masses / total_env_mass)
            scales = np.ones_like(base_masses)
            np.divide(new_masses, base_masses, out=scales, where=base_masses > 0.0)
            model.body_mass[env_ids] = new_masses
            model.body_inertia[env_ids] = model.body_inertia[env_ids] * scales[:, None]

    # Bioprinted skin includes anagen scalp hair mass on head body.
    if covering == "bioprinted_skin":
        hair_mass = float(
            cov_spec["vascular_interface"]["anagen_hair"]["scalp_mass_kg"]
        )
        if hair_mass > 0.0:
            head_id = ref["head_body_id"]
            old_head_m = float(model.body_mass[head_id])
            new_head_m = old_head_m + hair_mass
            scale = new_head_m / old_head_m if old_head_m > 0.0 else 1.0
            model.body_mass[head_id] = new_head_m
            model.body_inertia[head_id] = model.body_inertia[head_id] * scale

    # Scale joint damping only on non-hand/non-wrist joints (hands remain unobscured).
    flex_ratio = float(cov_spec["flex_stiffness_ratio"])
    non_hand_adrs = ref["non_hand_dof_adrs"]
    model.dof_damping[non_hand_adrs] = model.dof_damping[non_hand_adrs] * flex_ratio

    mujoco.mj_setConst(model, data)

    # Verify zero covering occlusion on bilateral 5-finger hands and wrist bodies/joints/tendons
    # using vectorized public MjModel array comparisons against cached baseline references.
    hands_unobscured = bool(cov_doc.get("hands_unobscured", False)) and bool(
        cov_spec.get("hands_unobscured", False)
    )
    if hands_unobscured:
        hands_unobscured = bool(
            np.all(
                np.abs(model.body_mass[ref["hand_body_ids"]] - ref["hand_body_mass"])
                <= 1e-12
            )
            and np.all(
                np.abs(
                    model.dof_damping[ref["hand_dof_adrs"]] - ref["hand_dof_damping"]
                )
                <= 1e-12
            )
            and np.all(
                np.abs(model.tendon_stiffness - ref["tendon_stiffness"]) <= 1e-12
            )
            and np.all(
                np.abs(model.tendon_damping - ref["tendon_damping"]) <= 1e-12
            )
            and np.all(
                np.abs(model.tendon_length0 - ref["tendon_length0"]) <= 1e-12
            )
            and np.array_equal(model.geom_contype, ref["geom_contype"])
            and np.array_equal(model.geom_conaffinity, ref["geom_conaffinity"])
        )

    return {
        "model": model,
        "data": data,
        "baseline_model": copy.copy(ref["baseline_model"]),
        "rig": rig,
        "covering_spec": cov_spec,
        "archetype_spec": arch_spec,
        "covering_doc": cov_doc,
        "archetype_doc": arch_doc,
        "hands_unobscured": hands_unobscured,
        "physics_xml_sha256": physics_xml_sha256,
        "mujoco_version": str(mujoco.__version__),
    }


def state_is_finite(data: Any) -> bool:
    """Return True if all key MuJoCo simulation buffers are finite."""
    import numpy as np  # lazy optional import

    return bool(
        np.all(np.isfinite(data.qpos))
        and np.all(np.isfinite(data.qvel))
        and np.all(np.isfinite(data.act))
        and np.all(np.isfinite(data.qacc))
        and np.all(np.isfinite(data.actuator_force))
    )


def compute_muscle_ctrl_for_qpos_target(
    model: Any,
    data: Any,
    q_ref: Any,
    *,
    kp: float = 120.0,
    kd: float = 8.0,
    baseline_ctrl: float = 0.05,
    gain: float = 0.08,
    ctrl_noise: Any = None,
) -> Any:
    """Project internal-joint PD torques onto 416 muscles via sparse CSR moment arms."""
    import numpy as np  # lazy optional import

    q_err = q_ref[7:] - data.qpos[7:]
    tau_des = kp * q_err - kd * data.qvel[6:]
    tau_full = np.zeros(model.nv, dtype=np.float64)
    tau_full[6:] = tau_des

    row_ids = np.repeat(np.arange(model.nu, dtype=np.int64), data.moment_rownnz)
    vals = data.actuator_moment * tau_full[data.moment_colind]
    proj = -np.bincount(row_ids, weights=vals, minlength=model.nu)
    ctrl = baseline_ctrl + gain * proj
    if ctrl_noise is not None:
        ctrl = ctrl + ctrl_noise
    return np.clip(ctrl, 0.0, 1.0)


def build_benchmark_result(
    *,
    benchmark_id: str,
    seed: int,
    covering: str,
    archetype: str,
    gravity_g: float,
    steps: int,
    physics_xml_sha256: str,
    mujoco_version: str,
    passed: bool,
    metrics: dict[str, Any],
    thresholds: dict[str, Any],
    summary: str,
) -> dict[str, Any]:
    """Build a canonical ``humanoid-robotics/benchmark-result/1`` payload."""
    return {
        "schema": RESULT_SCHEMA,
        "benchmark_id": str(benchmark_id),
        "seed": int(seed),
        "covering": str(covering),
        "archetype": str(archetype),
        "gravity_g": float(gravity_g),
        "steps": int(steps),
        "frame_skip": FRAME_SKIP,
        "physics_xml_sha256": str(physics_xml_sha256),
        "mujoco_version": str(mujoco_version),
        "simulation_only": True,
        "physical_operation_authorized": False,
        "passed": bool(passed),
        "metrics": metrics,
        "thresholds": thresholds,
        "summary": str(summary),
    }


def write_json_ascii(path: Path | str, payload: dict[str, Any]) -> Path:
    """Write deterministic pure-ASCII JSON to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    out.write_text(text, encoding="ascii")
    return out


def build_benchmark_arg_parser(description: str) -> argparse.ArgumentParser:
    """Create standard CLI argument parser shared by all benchmark modules."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--covering",
        type=str,
        default=DEFAULT_COVERING,
        choices=EXPECTED_COVERINGS,
    )
    parser.add_argument(
        "--archetype",
        type=str,
        default=DEFAULT_ARCHETYPE,
        choices=EXPECTED_ARCHETYPES,
    )
    parser.add_argument("--gravity-g", type=float, default=DEFAULT_GRAVITY_G)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def run_benchmark_cli(
    run_fn: Any,
    description: str,
    argv: list[str] | None = None,
) -> int:
    """Execute a benchmark module CLI and emit canonical JSON output."""
    parser = build_benchmark_arg_parser(description)
    args = parser.parse_args(argv)
    try:
        result = run_fn(
            seed=args.seed,
            covering=args.covering,
            archetype=args.archetype,
            gravity_g=args.gravity_g,
            steps=args.steps,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out is not None:
        write_json_ascii(args.out, result)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True))
    return 0 if result["passed"] else 1
