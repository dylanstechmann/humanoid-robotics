"""Simulation-side MuJoCo Studio plugin for Anthro-01 (hot-reloaded on save)."""

from __future__ import annotations

import importlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio import sim as studio_sim
from mujoco.studio import sim_history as studio_sim_history
import numpy as np

_STUDIO_DIR = Path(__file__).resolve().parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

REPO_ROOT = _STUDIO_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import messages as user_messages  # noqa: E402
from rl import export_policy  # noqa: E402
from rl import reference_gait  # noqa: E402
from tools.anthro import compose_anthro_scene  # noqa: E402

_COMPOSER_PATH = Path(compose_anthro_scene.__file__).resolve()
if (
    not hasattr(compose_anthro_scene, "DEFAULT_WORKBENCH_XML")
    or "dynamic_props"
    not in inspect.signature(compose_anthro_scene.build_anthro_visual_spec).parameters
):
    compose_anthro_scene = importlib.reload(compose_anthro_scene)
_COMPOSER_MTIME: float = _COMPOSER_PATH.stat().st_mtime

_QP_MOD: Any = None
_QP_MTIME: float = 0.0
_QP_GEN: int = 0
_BIMANUAL_MOD: Any = None
_BIMANUAL_MTIME: float = 0.0
_BIMANUAL_GEN: int = 0
_BALANCE_MOD: Any = None
_BALANCE_MTIME: float = 0.0
_BALANCE_GEN: int = 0
_UNWELDED_MOD: Any = None
_UNWELDED_MTIME: float = 0.0
_UNWELDED_GEN: int = 0
_STEP_MOD: Any = None
_STEP_MTIME: float = 0.0
_STEP_GEN: int = 0
_LOCO_MOD: Any = None
_LOCO_MTIME: float = 0.0
_LOCO_GEN: int = 0
_ENV_COV_MOD: Any = None
_ENV_COV_MTIME: float = 0.0
_ENV_COV_GEN: int = 0
_SAFETY_MOD: Any = None
_SAFETY_MTIME: float = 0.0
_SAFETY_GEN: int = 0
_SOCCER_MOD: Any = None
_SOCCER_MTIME: float = 0.0
_SOCCER_GEN: int = 0
_TENNIS_MOD: Any = None
_TENNIS_MTIME: float = 0.0
_TENNIS_GEN: int = 0
_JUICING_MOD: Any = None
_JUICING_MTIME: float = 0.0
_JUICING_GEN: int = 0
_PANCAKE_MOD: Any = None
_PANCAKE_MTIME: float = 0.0
_PANCAKE_GEN: int = 0
_LAUNDRY_MOD: Any = None
_LAUNDRY_MTIME: float = 0.0
_LAUNDRY_GEN: int = 0
_ASSEMBLY_MOD: Any = None
_ASSEMBLY_MTIME: float = 0.0
_ASSEMBLY_GEN: int = 0
_SAPLING_MOD: Any = None
_SAPLING_MTIME: float = 0.0
_SAPLING_GEN: int = 0

ANTHRO_NQ = 129
ANTHRO_NV = 128
ANTHRO_NU = 416


def _get_fresh_composer() -> Any:
    global compose_anthro_scene, _COMPOSER_MTIME
    try:
        current_mtime = _COMPOSER_PATH.stat().st_mtime
    except OSError:
        return compose_anthro_scene
    if (
        current_mtime != _COMPOSER_MTIME
        or not hasattr(compose_anthro_scene, "DEFAULT_WORKBENCH_XML")
        or "dynamic_props"
        not in inspect.signature(compose_anthro_scene.build_anthro_visual_spec).parameters
    ):
        compose_anthro_scene = importlib.reload(compose_anthro_scene)
        _COMPOSER_MTIME = current_mtime
    return compose_anthro_scene


def _get_fresh_qp() -> tuple[Any, int]:
    global _QP_MOD, _QP_MTIME, _QP_GEN
    if _QP_MOD is None:
        from tools.anthro import workbench_reach_qp as mod

        if (
            not hasattr(mod, "build_lifted_transit_waypoint")
            or not hasattr(mod, "WorkbenchPickPlaceStepper")
            or not hasattr(mod.WorkbenchPickPlaceStepper, "for_vial_to_tote")
            or not hasattr(mod.WorkbenchPickPlaceStepper, "phase_info_at")
            or not hasattr(mod, "run_workbench_vial_to_tote_harness")
            or not hasattr(mod, "run_workbench_vial_to_tote_gauntlet")
            or not hasattr(mod, "read_hand_tactile_feedback")
            or "q_err_clip"
            not in inspect.signature(mod.HillMuscleQPController.__init__).parameters
        ):
            mod = importlib.reload(mod)
        _QP_MOD = mod
        _QP_GEN += 1
        qp_path = Path(mod.__file__).resolve()
        try:
            _QP_MTIME = qp_path.stat().st_mtime
        except OSError:
            _QP_MTIME = 0.0
        return _QP_MOD, _QP_GEN
    qp_path = Path(_QP_MOD.__file__).resolve()
    try:
        cur_mtime = qp_path.stat().st_mtime
    except OSError:
        return _QP_MOD, _QP_GEN
    if (
        cur_mtime != _QP_MTIME
        or not hasattr(_QP_MOD, "build_lifted_transit_waypoint")
        or not hasattr(_QP_MOD, "WorkbenchPickPlaceStepper")
        or not hasattr(_QP_MOD.WorkbenchPickPlaceStepper, "for_vial_to_tote")
        or not hasattr(_QP_MOD.WorkbenchPickPlaceStepper, "phase_info_at")
        or not hasattr(_QP_MOD, "run_workbench_vial_to_tote_harness")
        or not hasattr(_QP_MOD, "run_workbench_vial_to_tote_gauntlet")
        or not hasattr(_QP_MOD, "read_hand_tactile_feedback")
        or not hasattr(_QP_MOD, "read_bilateral_hand_tactile_feedback")
        or "q_err_clip"
        not in inspect.signature(_QP_MOD.HillMuscleQPController.__init__).parameters
    ):
        _QP_MOD = importlib.reload(_QP_MOD)
        _QP_MTIME = cur_mtime
        _QP_GEN += 1
    return _QP_MOD, _QP_GEN


def _get_fresh_bimanual() -> tuple[Any, int]:
    global _BIMANUAL_MOD, _BIMANUAL_MTIME, _BIMANUAL_GEN
    _get_fresh_qp()
    if _BIMANUAL_MOD is None:
        from tools.anthro import bimanual_tote_qp as mod

        _BIMANUAL_MOD = mod
        _BIMANUAL_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _BIMANUAL_MTIME = path.stat().st_mtime
        except OSError:
            _BIMANUAL_MTIME = 0.0
        return _BIMANUAL_MOD, _BIMANUAL_GEN
    path = Path(_BIMANUAL_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _BIMANUAL_MOD, _BIMANUAL_GEN
    if cur_mtime != _BIMANUAL_MTIME or not hasattr(_BIMANUAL_MOD, "BimanualToteStepper"):
        _BIMANUAL_MOD = importlib.reload(_BIMANUAL_MOD)
        _BIMANUAL_MTIME = cur_mtime
        _BIMANUAL_GEN += 1
    return _BIMANUAL_MOD, _BIMANUAL_GEN


def _get_fresh_balance() -> tuple[Any, int]:
    global _BALANCE_MOD, _BALANCE_MTIME, _BALANCE_GEN
    _get_fresh_qp()
    if _BALANCE_MOD is None:
        from tools.anthro import stand_balance_qp as mod

        _BALANCE_MOD = mod
        _BALANCE_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _BALANCE_MTIME = path.stat().st_mtime
        except OSError:
            _BALANCE_MTIME = 0.0
        return _BALANCE_MOD, _BALANCE_GEN
    path = Path(_BALANCE_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _BALANCE_MOD, _BALANCE_GEN
    if cur_mtime != _BALANCE_MTIME or not hasattr(
        _BALANCE_MOD, "UnweldedStandBalanceController"
    ):
        _BALANCE_MOD = importlib.reload(_BALANCE_MOD)
        _BALANCE_MTIME = cur_mtime
        _BALANCE_GEN += 1
    return _BALANCE_MOD, _BALANCE_GEN


def _get_fresh_unwelded() -> tuple[Any, int]:
    global _UNWELDED_MOD, _UNWELDED_MTIME, _UNWELDED_GEN
    _get_fresh_qp()
    _get_fresh_bimanual()
    _get_fresh_balance()
    if _UNWELDED_MOD is None:
        from tools.anthro import unwelded_manipulation_qp as mod

        _UNWELDED_MOD = mod
        _UNWELDED_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _UNWELDED_MTIME = path.stat().st_mtime
        except OSError:
            _UNWELDED_MTIME = 0.0
        return _UNWELDED_MOD, _UNWELDED_GEN
    path = Path(_UNWELDED_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _UNWELDED_MOD, _UNWELDED_GEN
    if (
        cur_mtime != _UNWELDED_MTIME
        or not hasattr(_UNWELDED_MOD, "UnweldedPickPlaceStepper")
        or not hasattr(_UNWELDED_MOD, "UnweldedChainedWorkflowStepper")
    ):
        _UNWELDED_MOD = importlib.reload(_UNWELDED_MOD)
        _UNWELDED_MTIME = cur_mtime
        _UNWELDED_GEN += 1
    return _UNWELDED_MOD, _UNWELDED_GEN


def _get_fresh_step() -> tuple[Any, int]:
    global _STEP_MOD, _STEP_MTIME, _STEP_GEN
    _get_fresh_qp()
    _get_fresh_balance()
    if _STEP_MOD is None:
        from tools.anthro import bipedal_step_qp as mod

        _STEP_MOD = mod
        _STEP_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _STEP_MTIME = path.stat().st_mtime
        except OSError:
            _STEP_MTIME = 0.0
        return _STEP_MOD, _STEP_GEN
    path = Path(_STEP_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _STEP_MOD, _STEP_GEN
    if cur_mtime != _STEP_MTIME or not hasattr(
        _STEP_MOD, "UnweldedBipedalStepController"
    ):
        _STEP_MOD = importlib.reload(_STEP_MOD)
        _STEP_MTIME = cur_mtime
        _STEP_GEN += 1
    return _STEP_MOD, _STEP_GEN


def _get_fresh_loco_manip() -> tuple[Any, int]:
    global _LOCO_MOD, _LOCO_MTIME, _LOCO_GEN
    _get_fresh_qp()
    _get_fresh_balance()
    _get_fresh_unwelded()
    _get_fresh_step()
    if _LOCO_MOD is None:
        from tools.anthro import loco_manipulation_qp as mod

        _LOCO_MOD = mod
        _LOCO_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _LOCO_MTIME = path.stat().st_mtime
        except OSError:
            _LOCO_MTIME = 0.0
        return _LOCO_MOD, _LOCO_GEN
    path = Path(_LOCO_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _LOCO_MOD, _LOCO_GEN
    if cur_mtime != _LOCO_MTIME or not hasattr(_LOCO_MOD, "UnweldedLocoManipStepper"):
        _LOCO_MOD = importlib.reload(_LOCO_MOD)
        _LOCO_MTIME = cur_mtime
        _LOCO_GEN += 1
    return _LOCO_MOD, _LOCO_GEN


def _get_fresh_env_covering() -> tuple[Any, int]:
    global _ENV_COV_MOD, _ENV_COV_MTIME, _ENV_COV_GEN
    if _ENV_COV_MOD is None:
        from tools.anthro import env_covering_suite as mod

        _ENV_COV_MOD = mod
        _ENV_COV_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _ENV_COV_MTIME = path.stat().st_mtime
        except OSError:
            _ENV_COV_MTIME = 0.0
        return _ENV_COV_MOD, _ENV_COV_GEN
    path = Path(_ENV_COV_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _ENV_COV_MOD, _ENV_COV_GEN
    if cur_mtime != _ENV_COV_MTIME or not hasattr(
        _ENV_COV_MOD, "apply_non_bio_covering_and_gravity"
    ):
        _ENV_COV_MOD = importlib.reload(_ENV_COV_MOD)
        _ENV_COV_MTIME = cur_mtime
        _ENV_COV_GEN += 1
    return _ENV_COV_MOD, _ENV_COV_GEN


def _get_fresh_safety_rig() -> tuple[Any, int]:
    global _SAFETY_MOD, _SAFETY_MTIME, _SAFETY_GEN
    _get_fresh_qp()
    _get_fresh_balance()
    _get_fresh_env_covering()
    if _SAFETY_MOD is None:
        from tools.anthro import safety_harness_rig as mod

        _SAFETY_MOD = mod
        _SAFETY_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _SAFETY_MTIME = path.stat().st_mtime
        except OSError:
            _SAFETY_MTIME = 0.0
        return _SAFETY_MOD, _SAFETY_GEN
    path = Path(_SAFETY_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _SAFETY_MOD, _SAFETY_GEN
    if cur_mtime != _SAFETY_MTIME or not hasattr(_SAFETY_MOD, "SafetyRigMonitor"):
        _SAFETY_MOD = importlib.reload(_SAFETY_MOD)
        _SAFETY_MTIME = cur_mtime
        _SAFETY_GEN += 1
    return _SAFETY_MOD, _SAFETY_GEN


def _get_fresh_soccer() -> tuple[Any, int]:
    global _SOCCER_MOD, _SOCCER_MTIME, _SOCCER_GEN
    _get_fresh_safety_rig()
    if _SOCCER_MOD is None:
        from tools.anthro import soccer_goalie_qp as mod

        _SOCCER_MOD = mod
        _SOCCER_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _SOCCER_MTIME = path.stat().st_mtime
        except OSError:
            _SOCCER_MTIME = 0.0
        return _SOCCER_MOD, _SOCCER_GEN
    path = Path(_SOCCER_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _SOCCER_MOD, _SOCCER_GEN
    if cur_mtime != _SOCCER_MTIME or not hasattr(
        _SOCCER_MOD, "UnweldedSoccerGoalieController"
    ):
        _SOCCER_MOD = importlib.reload(_SOCCER_MOD)
        _SOCCER_MTIME = cur_mtime
        _SOCCER_GEN += 1
    return _SOCCER_MOD, _SOCCER_GEN


def _get_fresh_tennis() -> tuple[Any, int]:
    global _TENNIS_MOD, _TENNIS_MTIME, _TENNIS_GEN
    _get_fresh_safety_rig()
    if _TENNIS_MOD is None:
        from tools.anthro import tennis_rally_qp as mod

        _TENNIS_MOD = mod
        _TENNIS_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _TENNIS_MTIME = path.stat().st_mtime
        except OSError:
            _TENNIS_MTIME = 0.0
        return _TENNIS_MOD, _TENNIS_GEN
    path = Path(_TENNIS_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _TENNIS_MOD, _TENNIS_GEN
    if cur_mtime != _TENNIS_MTIME or not hasattr(
        _TENNIS_MOD, "UnweldedTennisRallyController"
    ):
        _TENNIS_MOD = importlib.reload(_TENNIS_MOD)
        _TENNIS_MTIME = cur_mtime
        _TENNIS_GEN += 1
    return _TENNIS_MOD, _TENNIS_GEN


def _get_fresh_fruit_juicing() -> tuple[Any, int]:
    global _JUICING_MOD, _JUICING_MTIME, _JUICING_GEN
    _get_fresh_safety_rig()
    _get_fresh_unwelded()
    if _JUICING_MOD is None:
        from tools.anthro import fruit_juicing_qp as mod

        _JUICING_MOD = mod
        _JUICING_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _JUICING_MTIME = path.stat().st_mtime
        except OSError:
            _JUICING_MTIME = 0.0
        return _JUICING_MOD, _JUICING_GEN
    path = Path(_JUICING_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _JUICING_MOD, _JUICING_GEN
    if cur_mtime != _JUICING_MTIME or not hasattr(
        _JUICING_MOD, "UnweldedFruitJuicingController"
    ):
        _JUICING_MOD = importlib.reload(_JUICING_MOD)
        _JUICING_MTIME = cur_mtime
        _JUICING_GEN += 1
    return _JUICING_MOD, _JUICING_GEN


def _get_fresh_pancake() -> tuple[Any, int]:
    global _PANCAKE_MOD, _PANCAKE_MTIME, _PANCAKE_GEN
    _get_fresh_safety_rig()
    if _PANCAKE_MOD is None:
        from tools.anthro import pancake_cooking_qp as mod

        _PANCAKE_MOD = mod
        _PANCAKE_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _PANCAKE_MTIME = path.stat().st_mtime
        except OSError:
            _PANCAKE_MTIME = 0.0
        return _PANCAKE_MOD, _PANCAKE_GEN
    path = Path(_PANCAKE_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _PANCAKE_MOD, _PANCAKE_GEN
    if cur_mtime != _PANCAKE_MTIME or not hasattr(
        _PANCAKE_MOD, "UnweldedPancakeCookingController"
    ):
        _PANCAKE_MOD = importlib.reload(_PANCAKE_MOD)
        _PANCAKE_MTIME = cur_mtime
        _PANCAKE_GEN += 1
    return _PANCAKE_MOD, _PANCAKE_GEN


def _get_fresh_laundry() -> tuple[Any, int]:
    global _LAUNDRY_MOD, _LAUNDRY_MTIME, _LAUNDRY_GEN
    _get_fresh_safety_rig()
    if _LAUNDRY_MOD is None:
        from tools.anthro import laundry_handling_qp as mod

        _LAUNDRY_MOD = mod
        _LAUNDRY_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _LAUNDRY_MTIME = path.stat().st_mtime
        except OSError:
            _LAUNDRY_MTIME = 0.0
        return _LAUNDRY_MOD, _LAUNDRY_GEN
    path = Path(_LAUNDRY_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _LAUNDRY_MOD, _LAUNDRY_GEN
    if cur_mtime != _LAUNDRY_MTIME or not hasattr(
        _LAUNDRY_MOD, "UnweldedLaundryHandlingController"
    ):
        _LAUNDRY_MOD = importlib.reload(_LAUNDRY_MOD)
        _LAUNDRY_MTIME = cur_mtime
        _LAUNDRY_GEN += 1
    return _LAUNDRY_MOD, _LAUNDRY_GEN


def _get_fresh_modular_assembly() -> tuple[Any, int]:
    global _ASSEMBLY_MOD, _ASSEMBLY_MTIME, _ASSEMBLY_GEN
    _get_fresh_safety_rig()
    _get_fresh_unwelded()
    if _ASSEMBLY_MOD is None:
        from tools.anthro import modular_plastic_assembly_qp as mod

        _ASSEMBLY_MOD = mod
        _ASSEMBLY_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _ASSEMBLY_MTIME = path.stat().st_mtime
        except OSError:
            _ASSEMBLY_MTIME = 0.0
        return _ASSEMBLY_MOD, _ASSEMBLY_GEN
    path = Path(_ASSEMBLY_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _ASSEMBLY_MOD, _ASSEMBLY_GEN
    if cur_mtime != _ASSEMBLY_MTIME or not hasattr(
        _ASSEMBLY_MOD, "UnweldedModularAssemblyController"
    ):
        _ASSEMBLY_MOD = importlib.reload(_ASSEMBLY_MOD)
        _ASSEMBLY_MTIME = cur_mtime
        _ASSEMBLY_GEN += 1
    return _ASSEMBLY_MOD, _ASSEMBLY_GEN


def _get_fresh_sapling_planting() -> tuple[Any, int]:
    global _SAPLING_MOD, _SAPLING_MTIME, _SAPLING_GEN
    _get_fresh_safety_rig()
    _get_fresh_unwelded()
    if _SAPLING_MOD is None:
        from tools.anthro import sapling_planting_qp as mod

        _SAPLING_MOD = mod
        _SAPLING_GEN += 1
        path = Path(mod.__file__).resolve()
        try:
            _SAPLING_MTIME = path.stat().st_mtime
        except OSError:
            _SAPLING_MTIME = 0.0
        return _SAPLING_MOD, _SAPLING_GEN
    path = Path(_SAPLING_MOD.__file__).resolve()
    try:
        cur_mtime = path.stat().st_mtime
    except OSError:
        return _SAPLING_MOD, _SAPLING_GEN
    if cur_mtime != _SAPLING_MTIME or not hasattr(
        _SAPLING_MOD, "UnweldedSaplingPlantingController"
    ):
        _SAPLING_MOD = importlib.reload(_SAPLING_MOD)
        _SAPLING_MTIME = cur_mtime
        _SAPLING_GEN += 1
    return _SAPLING_MOD, _SAPLING_GEN

DEFAULT_SMOKE_POLICY_PATH = (
    REPO_ROOT / "robots" / "anthro-01" / "policies" / "smoke_untrained.json"
)
DEFAULT_POLICY_REL = user_messages.DEFAULT_POLICY_REL

_POLICY_SEARCH_REL_DIRS: tuple[Path, ...] = (
    Path("robots") / "anthro-01" / "policies",
    Path("rl") / "runs",
)


def _is_valid_policy_file(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".json":
        return False
    if path.name.endswith("_parity_fixture.json"):
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(raw, dict) or raw.get("schema") != export_policy.POLICY_SCHEMA:
        return False
    try:
        export_policy.validate_policy_dict(raw)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def discover_available_policies(repo_root: Path = REPO_ROOT) -> tuple[str, ...]:
    """Scan ``robots/anthro-01/policies/*.json`` and ``rl/runs/**/*.json`` for policies.

    Returns sorted repo-relative POSIX paths (zero host-specific absolute paths).
    """
    root = Path(repo_root).resolve()
    found: set[str] = set()

    for rel_dir in _POLICY_SEARCH_REL_DIRS:
        base_dir = root / rel_dir
        if not base_dir.is_dir():
            continue
        base_resolved = base_dir.resolve()
        if rel_dir == Path("rl") / "runs":
            candidates = sorted(base_dir.rglob("*.json"))
        else:
            candidates = sorted(base_dir.glob("*.json"))
        for cand in candidates:
            resolved = cand.resolve()
            if not resolved.is_relative_to(base_resolved):
                continue
            if _is_valid_policy_file(resolved):
                found.add(resolved.relative_to(root).as_posix())

    ordered = sorted(found)
    if DEFAULT_POLICY_REL in ordered:
        ordered.remove(DEFAULT_POLICY_REL)
        ordered.insert(0, DEFAULT_POLICY_REL)
    elif not ordered:
        ordered.append(DEFAULT_POLICY_REL)
    return tuple(ordered)


def resolve_policy_rel_path(
    rel_path: str, repo_root: Path = REPO_ROOT
) -> Path | None:
    """Resolve a repo-relative policy path strictly within allowed policy directories."""
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        return None
    parts = Path(rel_path).parts
    if any(part in ("", ".", "..") for part in parts):
        return None

    root = Path(repo_root).resolve()
    candidate = (root / rel_path).resolve()
    allowed_roots = tuple((root / rel_dir).resolve() for rel_dir in _POLICY_SEARCH_REL_DIRS)
    if not any(candidate.is_relative_to(allowed) for allowed in allowed_roots):
        return None
    if not candidate.is_file():
        return None
    return candidate


_NEURAL_TASK_POLICY_SPECS: dict[str, tuple[str, str, str]] = {
    "physics_unwelded_bipedal_step_neural": (
        "bipedal_step",
        "bipedal_step",
        "_st_controller",
    ),
    "physics_unwelded_lunar_step_neural": (
        "bipedal_step",
        "bipedal_step_moon",
        "_st_controller",
    ),
    "physics_unwelded_martian_step_neural": (
        "bipedal_step",
        "bipedal_step_mars",
        "_st_controller",
    ),
    "physics_unwelded_soccer_goalie_neural": (
        "soccer_goalie",
        "soccer_goalie",
        "_sp_controller",
    ),
    "physics_unwelded_tennis_rally_neural": (
        "tennis_rally",
        "tennis_rally",
        "_sp_controller",
    ),
    "physics_unwelded_fruit_juicing_neural": (
        "fruit_juicing",
        "fruit_juicing",
        "_dom_controller",
    ),
    "physics_unwelded_pancake_cooking_neural": (
        "pancake_cooking",
        "pancake_cooking",
        "_dom_controller",
    ),
    "physics_unwelded_laundry_handling_neural": (
        "laundry_handling",
        "laundry_handling",
        "_dom_controller",
    ),
    "physics_unwelded_modular_assembly_neural": (
        "modular_plastic_assembly",
        "modular_plastic_assembly",
        "_asm_controller",
    ),
    "physics_unwelded_modular_assembly_mars_neural": (
        "modular_plastic_assembly",
        "modular_plastic_assembly_mars",
        "_asm_controller",
    ),
    "physics_unwelded_sapling_planting_neural": (
        "sapling_planting",
        "sapling_planting",
        "_asm_controller",
    ),
}


def _neural_task_policy_spec(play_mode: str) -> tuple[str, str, str] | None:
    return _NEURAL_TASK_POLICY_SPECS.get(play_mode)


class AnthroSimPlugin(plugin.SimPlugin):
    """Drives the Anthro-01 MjSpec scene, kinematic clips, and physics policy rollouts."""

    clip: str = "stand_neutral"
    phase: float = 0.0
    hand_posture: str = "open"
    covering: str = "none"
    include_tote: bool = True
    include_workbench: bool = False
    include_prop: bool = False
    tote_pos: tuple[float, float, float] | None = None
    workbench_pos: tuple[float, float, float] | None = None
    gravity_g: float = 1.0
    physical_covering: str = "none"
    sports_scene: str = ""
    domestic_scene: str = ""
    assembly_scene: str = ""
    assembly_include_pin_stage: bool = True
    sapling_scene_layout: str = "v1"
    pelvis_weld_stand: bool = False
    dynamic_props: bool = False
    hair_pigment: str = "obsidian_black"
    iris_pigment: str = "cyan_sensor"
    play_mode: str = "kinematic_play"
    selected_policy: str = DEFAULT_POLICY_REL
    policy_quality: str = "smoke_untrained"
    lod: str = "lod1"
    tonic_level: float = 0.05
    policy_frame_skip: int = 5
    kinematic_step_sleep_s: float = 0.016

    _rig_manifest: dict[str, Any] | None = None
    _policy_dict: dict[str, Any] | None = None
    _compiled_policy: dict[str, Any] | None = None
    _loaded_policy_rel: str | None = None
    _available_policies: tuple[str, ...] = ()
    _last_snapshot: user_messages.PlaybackStateSnapshot | None = None
    _last_snapshot_time: float | None = None
    _last_wall_time: float | None = None
    _actuator_names: tuple[str, ...] = ()
    _seen_model_path: str | None = None
    _paused: bool = False
    _speed_percent: float = 100.0
    _single_step_pending: bool = False
    _history_scrubbed: bool = False
    _history_ready: bool = False
    _kinematic_dirty: bool = True
    _applied_kinematic_key: tuple[str, float, str] | None = None
    _pending_physics_init: bool = False
    _snapshot_dirty: bool = True
    _stepped_this_tick: bool = False
    _last_policy_ctrl: np.ndarray | None = None
    _last_policy_ctrl_time: float | None = None
    _qp_topology: Any = None
    _qp_controller: Any = None
    _qp_mod_gen: int = -1
    _qp_q_stand: np.ndarray | None = None
    _qp_q_via: np.ndarray | None = None
    _qp_q_target: np.ndarray | None = None
    _qp_target_pos: np.ndarray | None = None
    _qp_wrist_error_mm: float = 0.0
    _qp_start_time: float | None = None
    _qp_hand_posture_dirty: bool = False
    _qp_resync_controller: bool = False
    _pp_stepper: Any = None
    _pp_mode: str = ""
    _pp_start_time: float | None = None
    _pp_phase: str = ""
    _pp_grasp_retained: bool = False
    _pp_slip_reference: np.ndarray | None = None
    _pp_slip_anchor_time: float | None = None
    _pp_slip_samples: list[tuple[float, float]] | None = None
    _pp_wrist_local_slip_mm: float | None = None
    _pp_peak_wrist_local_slip_mm: float | None = None
    _pp_thumb_force_n: float | None = None
    _pp_index_force_n: float | None = None
    _pp_max_shear_ratio: float | None = None
    _pp_reactive_squeeze_boost_n: float | None = None
    _pp_reactive_active: bool = False
    _pp_reactive_samples: list[tuple[float, float, bool]] | None = None
    _bm_stepper: Any = None
    _bm_mode: str = ""
    _bm_mod_gen: int = -1
    _uw_mod_gen: int = -1
    _bm_start_time: float | None = None
    _bm_tote_init_pos: np.ndarray | None = None
    _bm_phase: str = ""
    _bm_grasp_retained: bool = False
    _bm_right_force_n: float | None = None
    _bm_left_force_n: float | None = None
    _bm_tote_lift_mm: float | None = None
    _bm_tote_shift_mm: float | None = None
    _bm_tactile_xc_mm: float | None = None
    _bm_tactile_yc_mm: float | None = None
    _bm_tactile_dw_r_mm: float | None = None
    _bm_tactile_dw_l_mm: float | None = None
    _bm_tactile_dz_sag_mm: float | None = None
    _bm_tactile_dz_diff_mm: float | None = None
    _bm_right_tip_load_n: float | None = None
    _bm_left_tip_load_n: float | None = None
    _bm_both_seated: bool = False
    _bm_ctrl_history: list[tuple[float, np.ndarray, tuple[Any, ...], tuple[Any, ...]]] | None = None
    _pp_uw_ctrl_history: list[tuple[float, np.ndarray, tuple[Any, ...], tuple[Any, ...]]] | None = None
    _bal_controller: Any = None
    _bal_mod_gen: int = -1
    _bal_start_time: float | None = None
    _ch_stepper: Any = None
    _ch_start_time: float | None = None
    _ch_stage: int = 0
    _ch_phase: str = ""
    _ch_vial_inside_cavity: bool = False
    _ch_vial_upright_cos: float | None = None
    _ch_tote_upright_cos: float | None = None
    _ch_tote_airborne: bool = False
    _ch_tote_lift_mm: float | None = None
    _ch_tote_shift_mm: float | None = None
    _ch_grasp_retained: bool = False
    _ch_thumb_force_n: float | None = None
    _ch_index_force_n: float | None = None
    _ch_right_hand_force_n: float | None = None
    _ch_left_hand_force_n: float | None = None
    _ch_right_tip_load_n: float | None = None
    _ch_left_tip_load_n: float | None = None
    _ch_ctrl_history: list[tuple[float, np.ndarray, dict[str, Any], dict[str, Any]]] | None = None
    _st_controller: Any = None
    _st_mod_gen: int = -1
    _st_start_time: float | None = None
    _st_phase: str = ""
    _st_step_index: int = 0
    _st_completed_steps: int = 0
    _st_support_leg: str = ""
    _st_swing_leg: str = ""
    _st_r_clr_mm: float | None = None
    _st_l_clr_mm: float | None = None
    _st_sw_clr_mm: float | None = None
    _st_fwd_prog_m: float | None = None
    _st_com_fwd_prog_m: float | None = None
    _st_ctrl_history: list[tuple[float, np.ndarray, dict[str, Any], dict[str, Any]]] | None = None
    _st_mode: str = ""
    _st_pelvis_yaw_deg: float = 0.0
    _st_stance_width_mm: float | None = None
    _lm_stepper: Any = None
    _lm_mod_gen: int = -1
    _lm_start_time: float | None = None
    _lm_stage: int = 0
    _lm_phase: str = ""
    _lm_grasp_retained: bool = False
    _lm_goal_xy_err_mm: float | None = None
    _lm_ctrl_history: list[tuple[float, np.ndarray, dict[str, Any], dict[str, Any]]] | None = None
    _sp_controller: Any = None
    _sp_monitor: Any = None
    _sp_rig_cfg: Any = None
    _sp_mod_gen: int = -1
    _sp_start_time: float | None = None
    _sp_mode: str = ""
    _sp_launched: bool = False
    _sp_phase: str = ""
    _sp_tether_tension_n: float = 0.0
    _sp_court_shear_n: float = 0.0
    _sp_non_rubber_contacts: int = 0
    _sp_racket_clearance_mm: float | None = None
    _sp_racket_released: bool = False
    _sp_ball_contacted: bool = False
    _sp_shot_outcome: str = ""
    _sp_ctrl_history: list[tuple[float, np.ndarray, dict[str, Any], dict[str, Any], bool, bool]] | None = None
    _dom_controller: Any = None
    _dom_monitor: Any = None
    _dom_rig_cfg: Any = None
    _dom_mod_gen: int = -1
    _dom_start_time: float | None = None
    _dom_mode: str = ""
    _dom_phase: str = ""
    _dom_primary_metric: float = 0.0
    _dom_secondary_metric: float = 0.0
    _dom_hazard_count: int = 0
    _dom_tether_tension_n: float = 0.0
    _dom_non_rubber_contacts: int = 0
    _dom_status: str = ""
    _dom_init_area: float = 0.05
    _dom_ctrl_history: list[tuple[float, np.ndarray, dict[str, Any], dict[str, Any]]] | None = None
    _asm_controller: Any = None
    _asm_monitor: Any = None
    _asm_rig_cfg: Any = None
    _asm_mod_gen: int = -1
    _asm_start_time: float | None = None
    _asm_mode: str = ""
    _asm_phase: str = ""
    _asm_primary_metric: float = 0.0
    _asm_secondary_metric: float = 0.0
    _asm_tether_tension_n: float = 0.0
    _asm_non_rubber_contacts: int = 0
    _asm_status: str = ""
    _asm_ctrl_history: list[tuple[float, np.ndarray, dict[str, Any], dict[str, Any]]] | None = None
    _overlay_applied_model_id: int = -1
    _active_preset: str = ""
    _cached_neural_policy_qualities: dict[str, str] | None = None

    @staticmethod
    def _neural_task_policy_spec(play_mode: str) -> tuple[str, str, str] | None:
        return _neural_task_policy_spec(play_mode)

    @staticmethod
    def _is_kinematic_mode(mode: str) -> bool:
        return user_messages.is_kinematic_mode(mode)

    @staticmethod
    def _is_policy_mode(mode: str) -> bool:
        return user_messages.is_policy_mode(mode)

    @staticmethod
    def _is_workbench_qp_mode(mode: str) -> bool:
        return user_messages.is_workbench_qp_mode(mode)

    @staticmethod
    def _is_unwelded_pick_place_mode(mode: str) -> bool:
        return user_messages.is_unwelded_pick_place_mode(mode)

    @staticmethod
    def _is_pick_place_mode(mode: str) -> bool:
        return user_messages.is_pick_place_mode(mode)

    @staticmethod
    def _is_unwelded_bimanual_mode(mode: str) -> bool:
        return user_messages.is_unwelded_bimanual_mode(mode)

    @staticmethod
    def _is_bimanual_mode(mode: str) -> bool:
        return user_messages.is_bimanual_mode(mode)

    @staticmethod
    def _is_chained_mode(mode: str) -> bool:
        return user_messages.is_chained_mode(mode)

    @staticmethod
    def _is_bipedal_step_mode(mode: str) -> bool:
        return user_messages.is_bipedal_step_mode(mode)

    @staticmethod
    def _is_loco_manip_mode(mode: str) -> bool:
        return user_messages.is_loco_manip_mode(mode)

    @staticmethod
    def _is_sports_mode(mode: str) -> bool:
        return user_messages.is_sports_mode(mode)

    @staticmethod
    def _is_neural_task_mode(mode: str) -> bool:
        return user_messages.is_neural_task_mode(mode)

    @staticmethod
    def _is_domestic_mode(mode: str) -> bool:
        return user_messages.is_domestic_mode(mode)

    @staticmethod
    def _is_assembly_mode(mode: str) -> bool:
        return user_messages.is_assembly_mode(mode)

    _PLAY_MODE_TO_PRESET: dict[str, str] = {
        "physics_vial_to_tote_qp": "pick_place_vial_to_tote",
        "physics_bimanual_tote_qp": "bimanual_tote_lift",
        "physics_tactile_bimanual_tote_qp": "tactile_bimanual_tote",
        "physics_stand_balance_qp": "unwelded_stand_balance",
        "physics_unwelded_pick_place_qp": "unwelded_pick_place",
        "physics_unwelded_vial_to_tote_qp": "unwelded_vial_to_tote",
        "physics_unwelded_bimanual_tote_qp": "unwelded_bimanual_tote",
        "physics_unwelded_chained_workflow_qp": "unwelded_chained_workflow",
        "physics_unwelded_bipedal_step_qp": "unwelded_bipedal_step",
        "physics_unwelded_bipedal_step_neural": "unwelded_bipedal_step_neural",
        "physics_unwelded_yaw_turn_qp": "unwelded_yaw_turn",
        "physics_unwelded_loco_manip_qp": "unwelded_walk_and_pick",
        "physics_unwelded_lunar_step_qp": "unwelded_lunar_step",
        "physics_unwelded_lunar_step_neural": "unwelded_lunar_step_neural",
        "physics_unwelded_martian_step_neural": "unwelded_martian_step_neural",
        "physics_unwelded_soccer_goalie_qp": "unwelded_soccer_goalie",
        "physics_unwelded_soccer_goalie_neural": "unwelded_soccer_goalie_neural",
        "physics_unwelded_tennis_rally_qp": "unwelded_tennis_rally",
        "physics_unwelded_tennis_rally_neural": "unwelded_tennis_rally_neural",
        "physics_unwelded_fruit_juicing_qp": "unwelded_fruit_juicing",
        "physics_unwelded_fruit_juicing_neural": "unwelded_fruit_juicing_neural",
        "physics_unwelded_pancake_cooking_qp": "unwelded_pancake_cooking",
        "physics_unwelded_pancake_cooking_neural": "unwelded_pancake_cooking_neural",
        "physics_unwelded_laundry_handling_qp": "unwelded_laundry_handling",
        "physics_unwelded_laundry_handling_neural": "unwelded_laundry_handling_neural",
        "physics_unwelded_modular_assembly_qp": "unwelded_modular_assembly",
        "physics_unwelded_modular_assembly_neural": "unwelded_modular_assembly_neural",
        "physics_unwelded_modular_assembly_mars_neural": "unwelded_modular_assembly_mars_neural",
        "physics_unwelded_sapling_planting_qp": "unwelded_sapling_planting",
        "physics_unwelded_sapling_planting_neural": "unwelded_sapling_planting_neural",
    }

    def _resolve_controller_kind(self) -> str:
        if self._is_neural_task_mode(self.play_mode):
            active_ctrl: Any = None
            if self._is_assembly_mode(self.play_mode):
                active_ctrl = self._asm_controller
            elif self._is_domestic_mode(self.play_mode):
                active_ctrl = self._dom_controller
            elif self._is_sports_mode(self.play_mode):
                active_ctrl = self._sp_controller
            elif self._is_bipedal_step_mode(self.play_mode):
                active_ctrl = self._st_controller
            if active_ctrl is not None and hasattr(active_ctrl, "controller_kind"):
                return str(active_ctrl.controller_kind)
            if self.play_mode in (
                "physics_unwelded_fruit_juicing_neural",
                "physics_unwelded_sapling_planting_neural",
            ):
                return "neural_hierarchical_gru"
            if self.play_mode == "physics_unwelded_soccer_goalie_neural":
                return "neural_mlp"
            return "neural_gru"
        if self._is_kinematic_mode(self.play_mode):
            return "kinematic"
        if self._is_policy_mode(self.play_mode):
            return "neural_mlp"
        if self.play_mode == "physics_tonic":
            return "tonic"
        return "qp"

    @staticmethod
    def _is_balance_mode(mode: str) -> bool:
        return user_messages.is_balance_mode(mode)

    @staticmethod
    def _is_physics_mode(mode: str) -> bool:
        return user_messages.is_physics_mode(mode)

    @staticmethod
    def _normalize_tote_pos(val: Any) -> tuple[float, float, float] | None:
        if val is None:
            return None
        return (float(val[0]), float(val[1]), float(val[2]))

    def _matches_preset_spec(self, spec: dict[str, Any]) -> bool:
        return bool(
            bool(spec["include_workbench"]) == bool(self.include_workbench)
            and bool(spec["include_tote"]) == bool(self.include_tote)
            and bool(spec["include_prop"]) == bool(self.include_prop)
            and bool(spec["pelvis_weld_stand"]) == bool(self.pelvis_weld_stand)
            and bool(spec["dynamic_props"]) == bool(self.dynamic_props)
            and self._normalize_tote_pos(spec.get("tote_pos"))
            == self._normalize_tote_pos(self.tote_pos)
            and self._normalize_tote_pos(spec.get("workbench_pos"))
            == self._normalize_tote_pos(self.workbench_pos)
            and abs(float(spec.get("gravity_g", 1.0)) - float(self.gravity_g)) < 1e-6
            and str(spec.get("physical_covering", "none")) == str(self.physical_covering)
            and str(spec.get("sports_scene", "")) == str(self.sports_scene)
            and str(spec.get("domestic_scene", "")) == str(self.domestic_scene)
            and str(spec.get("assembly_scene", "")) == str(self.assembly_scene)
            and bool(spec.get("assembly_include_pin_stage", True))
            == bool(self.assembly_include_pin_stage)
            and str(spec.get("sapling_scene_layout", "v1"))
            == str(self.sapling_scene_layout)
            and str(spec["play_mode"]) == str(self.play_mode)
        )

    def _resolve_active_preset(self) -> str:
        specs = getattr(user_messages, "WORKBENCH_PRESET_SPECS", {})
        if self._active_preset in specs and self._matches_preset_spec(
            specs[self._active_preset]
        ):
            return self._active_preset
        for name in getattr(user_messages, "WORKBENCH_PRESETS", ()):
            spec = specs.get(name)
            if spec is not None and self._matches_preset_spec(spec):
                return str(name)
        return ""

    def _ensure_rig_manifest(self) -> dict[str, Any]:
        if self._rig_manifest is None:
            self._rig_manifest = reference_gait.load_rig_manifest()
        return self._rig_manifest

    def _resolve_snapshot_policy_quality(self) -> str:
        if self._is_neural_task_mode(self.play_mode):
            spec = _neural_task_policy_spec(self.play_mode)
            if spec is not None:
                expected_task, pol_key, slot_attr = spec
                from tools.anthro.studio import neural_task_controller as ntc

                pol_rel = ntc.PROMOTED_STUDIO_NEURAL_POLICIES.get(pol_key, "")
                ctrl = getattr(self, slot_attr, None)
                if ctrl is not None and pol_rel:
                    ctrl_task = getattr(ctrl, "task", None)
                    ctrl_path_name = Path(str(getattr(ctrl, "policy_path", ""))).name
                    ctrl_quality = str(getattr(ctrl, "policy_quality", "") or "")
                    if (
                        ctrl_task == expected_task
                        and ctrl_path_name == Path(pol_rel).name
                        and ctrl_quality
                    ):
                        return ctrl_quality
                if self._cached_neural_policy_qualities is None:
                    self._cached_neural_policy_qualities = {}
                cached = self._cached_neural_policy_qualities.get(pol_key)
                if cached:
                    return cached
                if pol_rel:
                    pol_path = resolve_policy_rel_path(pol_rel, REPO_ROOT)
                    if pol_path is not None:
                        try:
                            raw = json.loads(pol_path.read_text(encoding="ascii"))
                            quality = str(
                                raw.get("policy_quality", raw.get("quality", "")) or ""
                            )
                            if quality:
                                self._cached_neural_policy_qualities[pol_key] = quality
                                return quality
                        except Exception:
                            pass
                return "neural_policy"
        return self.policy_quality

    def _sync_policy_quality(self) -> None:
        resolved = resolve_policy_rel_path(self.selected_policy, REPO_ROOT)
        if resolved is None and DEFAULT_SMOKE_POLICY_PATH.is_file():
            resolved = DEFAULT_SMOKE_POLICY_PATH
        if resolved is None:
            self.policy_quality = "smoke_untrained"
            return
        try:
            raw = json.loads(resolved.read_text(encoding="utf-8"))
            self.policy_quality = str(raw.get("quality", "smoke_untrained"))
        except Exception:
            self.policy_quality = "smoke_untrained"

    def _refresh_available_policies(self) -> tuple[str, ...]:
        self._available_policies = discover_available_policies(REPO_ROOT)
        if self.selected_policy not in self._available_policies:
            self.selected_policy = self._available_policies[0]
            self._policy_dict = None
            self._compiled_policy = None
            self._loaded_policy_rel = None
            self._last_policy_ctrl = None
            self._last_policy_ctrl_time = None
            self._sync_policy_quality()
        return self._available_policies

    def _ensure_policy(self) -> dict[str, Any]:
        if (
            self._policy_dict is None
            or self._loaded_policy_rel != self.selected_policy
        ):
            resolved = resolve_policy_rel_path(self.selected_policy, REPO_ROOT)
            if resolved is None:
                resolved = DEFAULT_SMOKE_POLICY_PATH
                self.selected_policy = DEFAULT_POLICY_REL
            raw = json.loads(resolved.read_text(encoding="utf-8"))
            export_policy.validate_policy_dict(raw)
            self._policy_dict = raw
            self._compiled_policy = None
            self._loaded_policy_rel = self.selected_policy
            self.policy_quality = str(raw.get("quality", "smoke_untrained"))
        return self._policy_dict

    def _ensure_compiled_policy(self) -> dict[str, Any]:
        policy = self._ensure_policy()
        if self._compiled_policy is None:
            self._compiled_policy = export_policy.compile_policy_numpy(policy)
        return self._compiled_policy

    def _watched_files(self) -> list[Path]:
        composer = _get_fresh_composer()
        watched = [
            composer.DEFAULT_PHYSICS_XML,
            composer.DEFAULT_RIG_MANIFEST,
        ]
        if composer.DEFAULT_COVERINGS_JSON.is_file():
            watched.append(composer.DEFAULT_COVERINGS_JSON)
        if self.include_workbench and composer.DEFAULT_WORKBENCH_XML.is_file():
            watched.append(composer.DEFAULT_WORKBENCH_XML)
        if self.include_tote and composer.DEFAULT_TOTE_XML.is_file():
            watched.append(composer.DEFAULT_TOTE_XML)
        if self.include_prop and composer.DEFAULT_PROP_XML.is_file():
            watched.append(composer.DEFAULT_PROP_XML)
        return watched

    def _build_sports_rig_config(self) -> Any:
        safety_mod, _ = _get_fresh_safety_rig()
        return safety_mod.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=(self.sports_scene == "tennis_rally"),
            racket_weld_enabled=True,
            court_protection=True,
            court_covering=(
                self.physical_covering
                if self.physical_covering not in ("", "none")
                else "elastomer_rubber"
            ),
            gravity_g=float(self.gravity_g),
        )

    def _build_domestic_rig_config(self) -> Any:
        safety_mod, _ = _get_fresh_safety_rig()
        return safety_mod.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering=(
                self.physical_covering
                if self.physical_covering not in ("", "none")
                else "elastomer_rubber"
            ),
            gravity_g=float(self.gravity_g),
        )

    def _build_assembly_rig_config(self) -> Any:
        safety_mod, _ = _get_fresh_safety_rig()
        return safety_mod.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.30 if self.assembly_scene == "sapling_planting" else 0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering=(
                self.physical_covering
                if self.physical_covering not in ("", "none")
                else "elastomer_rubber"
            ),
            gravity_g=float(self.gravity_g),
        )

    def _build_spec(self) -> mujoco.MjSpec:
        if self.sports_scene == "soccer_goalie":
            soccer_mod, _ = _get_fresh_soccer()
            cfg = self._build_sports_rig_config()
            self._sp_rig_cfg = cfg
            shot0 = soccer_mod.build_default_soccer_shots()[0]
            spec, _ = soccer_mod.build_soccer_goalie_scene_spec(
                rig_config=cfg,
                ball_spawn_xyz=shot0.start_pos_m,
                lod=self.lod,
                covering=self.covering,
            )
            return spec
        if self.sports_scene == "tennis_rally":
            tennis_mod, _ = _get_fresh_tennis()
            cfg = self._build_sports_rig_config()
            self._sp_rig_cfg = cfg
            feed0 = tennis_mod.build_default_tennis_trials()[0].feeds[0]
            spec, _ = tennis_mod.build_tennis_rally_scene_spec(
                rig_config=cfg,
                ball_spawn_xyz=feed0.start_pos_m,
                lod=self.lod,
                covering=self.covering,
            )
            return spec
        if self.domestic_scene == "fruit_juicing":
            fj_mod, _ = _get_fresh_fruit_juicing()
            cfg = self._build_domestic_rig_config()
            self._dom_rig_cfg = cfg
            spec, _ = fj_mod.build_fruit_juicing_scene_spec(
                rig_config=cfg,
                lod=self.lod,
                covering=self.covering,
            )
            return spec
        if self.domestic_scene == "pancake_cooking":
            pc_mod, _ = _get_fresh_pancake()
            cfg = self._build_domestic_rig_config()
            self._dom_rig_cfg = cfg
            spec, _ = pc_mod.build_pancake_cooking_scene_spec(
                rig_config=cfg,
                lod=self.lod,
                covering=self.covering,
            )
            return spec
        if self.domestic_scene == "laundry_handling":
            lh_mod, _ = _get_fresh_laundry()
            cfg = self._build_domestic_rig_config()
            self._dom_rig_cfg = cfg
            spec, _ = lh_mod.build_laundry_handling_scene_spec(
                rig_config=cfg,
                garment_tier="hinged_garment",
                lod=self.lod,
                covering=self.covering,
            )
            return spec
        if self.assembly_scene == "modular_plastic_assembly":
            asm_mod, _ = _get_fresh_modular_assembly()
            cfg = self._build_assembly_rig_config()
            self._asm_rig_cfg = cfg
            phys_cov = (
                self.physical_covering
                if self.physical_covering not in ("", "none")
                else "elastomer_rubber"
            )
            spec, _ = asm_mod.build_modular_assembly_scene_spec(
                rig_config=cfg,
                gravity_g=float(self.gravity_g),
                covering=phys_cov,
                include_pin_stage=bool(self.assembly_include_pin_stage),
                lod=self.lod,
            )
            return spec
        if self.assembly_scene == "sapling_planting":
            sap_mod, _ = _get_fresh_sapling_planting()
            cfg = self._build_assembly_rig_config()
            self._asm_rig_cfg = cfg
            phys_cov = (
                self.physical_covering
                if self.physical_covering not in ("", "none")
                else "elastomer_rubber"
            )
            spec, _ = sap_mod.build_sapling_planting_scene_spec(
                rig_config=cfg,
                gravity_g=float(self.gravity_g),
                covering=phys_cov,
                scene_layout=str(self.sapling_scene_layout),
                lod=self.lod,
            )
            return spec
        composer = _get_fresh_composer()
        spec = composer.build_anthro_visual_spec(
            lod=self.lod,
            covering=self.covering,
            hair_pigment=self.hair_pigment,
            iris_pigment=self.iris_pigment,
            include_workbench=self.include_workbench,
            workbench_pos=(
                self.workbench_pos
                if self.workbench_pos is not None
                else composer.DEFAULT_WORKBENCH_POS
            ),
            include_tote=self.include_tote,
            tote_pos=self.tote_pos,
            include_prop=self.include_prop,
            dynamic_props=self.dynamic_props,
            pelvis_weld_stand=self.pelvis_weld_stand,
            strip_freejoint=False,
            include_floor=True,
        )
        if abs(float(self.gravity_g) - 1.0) > 1e-9:
            spec.option.gravity = [0.0, 0.0, -9.81 * float(self.gravity_g)]
        return spec

    def _reset_pp_slip_state(self) -> None:
        self._pp_slip_reference = None
        self._pp_slip_anchor_time = None
        self._pp_slip_samples = None
        self._pp_wrist_local_slip_mm = None
        self._pp_peak_wrist_local_slip_mm = None

    def _reset_pp_contact_state(self) -> None:
        self._pp_thumb_force_n = None
        self._pp_index_force_n = None
        self._pp_max_shear_ratio = None
        self._pp_reactive_squeeze_boost_n = None
        self._pp_reactive_active = False
        self._pp_reactive_samples = None

    def _reset_bimanual_state(self) -> None:
        self._bm_stepper = None
        self._bm_mode = ""
        self._bm_start_time = None
        self._bm_tote_init_pos = None
        self._bm_phase = ""
        self._bm_grasp_retained = False
        self._bm_right_force_n = None
        self._bm_left_force_n = None
        self._bm_tote_lift_mm = None
        self._bm_tote_shift_mm = None
        self._bm_tactile_xc_mm = None
        self._bm_tactile_yc_mm = None
        self._bm_tactile_dw_r_mm = None
        self._bm_tactile_dw_l_mm = None
        self._bm_tactile_dz_sag_mm = None
        self._bm_tactile_dz_diff_mm = None
        self._bm_right_tip_load_n = None
        self._bm_left_tip_load_n = None
        self._bm_both_seated = False
        self._bm_ctrl_history = None
        self._qp_wrist_error_mm = 0.0

    def _reset_balance_state(self) -> None:
        self._bal_controller = None
        self._bal_start_time = None

    def _reset_chained_state(self) -> None:
        self._ch_stepper = None
        self._ch_start_time = None
        self._ch_stage = 0
        self._ch_phase = ""
        self._ch_vial_inside_cavity = False
        self._ch_vial_upright_cos = None
        self._ch_tote_upright_cos = None
        self._ch_tote_airborne = False
        self._ch_tote_lift_mm = None
        self._ch_tote_shift_mm = None
        self._ch_grasp_retained = False
        self._ch_thumb_force_n = None
        self._ch_index_force_n = None
        self._ch_right_hand_force_n = None
        self._ch_left_hand_force_n = None
        self._ch_right_tip_load_n = None
        self._ch_left_tip_load_n = None
        self._ch_ctrl_history = None

    def _reset_step_state(self) -> None:
        self._st_controller = None
        self._st_start_time = None
        self._st_phase = ""
        self._st_step_index = 0
        self._st_completed_steps = 0
        self._st_support_leg = ""
        self._st_swing_leg = ""
        self._st_r_clr_mm = None
        self._st_l_clr_mm = None
        self._st_sw_clr_mm = None
        self._st_fwd_prog_m = None
        self._st_com_fwd_prog_m = None
        self._st_ctrl_history = None
        self._st_mode = ""
        self._st_pelvis_yaw_deg = 0.0
        self._st_stance_width_mm = None

    def _reset_loco_manip_state(self) -> None:
        self._lm_stepper = None
        self._lm_start_time = None
        self._lm_stage = 0
        self._lm_phase = ""
        self._lm_grasp_retained = False
        self._lm_goal_xy_err_mm = None
        self._lm_ctrl_history = None

    def _reset_sports_state(self) -> None:
        self._sp_controller = None
        self._sp_monitor = None
        self._sp_start_time = None
        self._sp_mode = ""
        self._sp_launched = False
        self._sp_phase = ""
        self._sp_tether_tension_n = 0.0
        self._sp_court_shear_n = 0.0
        self._sp_non_rubber_contacts = 0
        self._sp_racket_clearance_mm = None
        self._sp_racket_released = False
        self._sp_ball_contacted = False
        self._sp_shot_outcome = ""
        self._sp_ctrl_history = None

    def _reset_domestic_state(self) -> None:
        self._dom_controller = None
        self._dom_monitor = None
        self._dom_start_time = None
        self._dom_mode = ""
        self._dom_phase = ""
        self._dom_primary_metric = 0.0
        self._dom_secondary_metric = 0.0
        self._dom_hazard_count = 0
        self._dom_tether_tension_n = 0.0
        self._dom_non_rubber_contacts = 0
        self._dom_status = ""
        self._dom_init_area = 0.05
        self._dom_ctrl_history = None

    def _reset_assembly_state(self) -> None:
        self._asm_controller = None
        self._asm_monitor = None
        self._asm_start_time = None
        self._asm_mode = ""
        self._asm_phase = ""
        self._asm_primary_metric = 0.0
        self._asm_secondary_metric = 0.0
        self._asm_tether_tension_n = 0.0
        self._asm_non_rubber_contacts = 0
        self._asm_status = ""
        self._asm_ctrl_history = None

    def _reset_qp_state(self) -> None:
        self._qp_q_stand = None
        self._qp_q_via = None
        self._qp_q_target = None
        self._qp_target_pos = None
        self._qp_start_time = None
        self._qp_wrist_error_mm = 0.0
        self._qp_hand_posture_dirty = False
        self._qp_resync_controller = False
        self._pp_stepper = None
        self._pp_mode = ""
        self._pp_start_time = None
        self._pp_phase = ""
        self._pp_grasp_retained = False
        self._pp_uw_ctrl_history = None
        self._reset_pp_slip_state()
        self._reset_pp_contact_state()
        self._reset_bimanual_state()
        self._reset_balance_state()
        self._reset_chained_state()
        self._reset_step_state()
        self._reset_loco_manip_state()
        self._reset_sports_state()
        self._reset_domestic_state()
        self._reset_assembly_state()
        if self._qp_controller is not None:
            self._qp_controller.reset(self.tonic_level)

    def _ensure_workbench_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any, Any, np.ndarray, np.ndarray, np.ndarray]:
        qp_mod, qp_gen = _get_fresh_qp()
        composer = _get_fresh_composer()
        if self._qp_mod_gen != qp_gen:
            self._qp_topology = None
            self._qp_controller = None
            self._qp_mod_gen = qp_gen
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if self._qp_controller is None:
            self._qp_controller = qp_mod.HillMuscleQPController(self._qp_topology)
            self._qp_controller.reset(self.tonic_level)
        if (
            self._qp_start_time is not None
            and float(data.time) < float(self._qp_start_time) - 1e-9
        ):
            # Scrubbed back earlier than when this QP reach began: re-anchor cleanly
            # from the restored configuration instead of snapping to a stale pose.
            self._reset_qp_state()
        if (
            self._qp_q_stand is None
            or self._qp_q_via is None
            or self._qp_q_target is None
            or self._qp_target_pos is None
        ):
            q_stand_neutral = np.array(
                reference_gait.build_standing_qpos(self._ensure_rig_manifest()),
                dtype=np.float64,
            )
            q_start = self._qp_topology.apply_couplings(
                data.qpos[:ANTHRO_NQ], clamp_limits=True
            )
            default_hover = np.array([0.175, -0.32, 1.10], dtype=np.float64)
            target_pos = default_hover
            if self.include_workbench:
                try:
                    anchor = data.site("prop_cap_top_site").xpos.copy()
                    if float(anchor[2]) >= float(composer.WORKBENCH_SURFACE_Z) - 0.05:
                        target_pos = anchor + np.asarray(
                            qp_mod.DEFAULT_HOVER_OFFSET, dtype=np.float64
                        )
                except KeyError:
                    target_pos = default_hover
            ik_res = qp_mod.solve_coupling_aware_ik(
                model,
                self._qp_topology,
                {"lunate_l": target_pos},
                q_init=q_stand_neutral,
                active_joint_names=(
                    qp_mod.TRUNK_IND_JOINTS | qp_mod.ARM_IND_JOINTS_L
                ),
                hand_posture=self.hand_posture,
                tabletop_z=(
                    composer.WORKBENCH_SURFACE_Z if self.include_workbench else None
                ),
                clearance_margin_m=0.045,
            )
            self._qp_q_stand = q_start
            self._qp_q_target = ik_res["qpos"]
            self._qp_q_via = qp_mod.build_lifted_transit_waypoint(
                self._qp_topology, q_start, self._qp_q_target
            )
            self._qp_target_pos = target_pos
            self._qp_start_time = float(data.time)
            self._qp_hand_posture_dirty = False
            self._qp_resync_controller = True
        elif self._qp_hand_posture_dirty:
            # Update finger posture smoothly in place without resetting _qp_start_time
            # or snapping the reaching arm back to q_stand.
            updated = np.array(
                reference_gait.apply_hand_posture(
                    self._ensure_rig_manifest(),
                    self._qp_q_target.tolist(),
                    self.hand_posture,
                ),
                dtype=np.float64,
            )
            self._qp_q_target = self._qp_topology.apply_couplings(updated, clamp_limits=True)
            self._qp_q_via = qp_mod.build_lifted_transit_waypoint(
                self._qp_topology, self._qp_q_stand, self._qp_q_target
            )
            self._qp_hand_posture_dirty = False
        if self._qp_resync_controller:
            self._qp_controller.reset(self.tonic_level)
            nu = min(int(model.nu), ANTHRO_NU)
            self._qp_controller._a_prev[:nu] = np.clip(data.act[:nu], 0.0, 1.0)
            self._qp_resync_controller = False
        return (
            qp_mod,
            self._qp_topology,
            self._qp_controller,
            self._qp_q_stand,
            self._qp_q_target,
            self._qp_target_pos,
        )

    def _compute_workbench_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, dt_ctrl: float
    ) -> np.ndarray:
        qp_mod, topo, controller, q_stand, q_target, target_pos = self._ensure_workbench_qp(
            model, data
        )
        t0 = 0.0 if self._qp_start_time is None else float(self._qp_start_time)
        ramp_duration_s = 1.5
        elapsed = max(0.0, float(data.time) - t0)
        alpha = min(1.0, elapsed / ramp_duration_s)
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        ds_dt = (
            0.7 * (6.0 * alpha * (1.0 - alpha)) / ramp_duration_s
            if alpha < 1.0
            else 0.0
        )
        q_via = self._qp_q_via
        if q_via is not None:
            q_ref, qd_ref = qp_mod.interpolate_coupled_transit_pose_and_vel(
                topo, q_stand, q_via, q_target, s, ds_dt
            )
        else:
            q_ref, qd_ref = qp_mod.interpolate_coupled_pose_and_vel(
                topo, q_stand, q_target, s, ds_dt
            )
        ctrl, _ = controller.compute_ctrl(
            model, data, q_ref, qd_ref_anthro=qd_ref, dt_ctrl=dt_ctrl
        )
        self._qp_wrist_error_mm = (
            float(np.linalg.norm(target_pos - data.body("lunate_l").xpos)) * 1000.0
        )
        return ctrl

    @staticmethod
    def _capture_pp_state(stepper: Any) -> tuple[Any, ...]:
        sb = getattr(stepper, "stand_balance", None)
        pre_keep = getattr(stepper, "_pre_keep", None)
        kd_null = getattr(stepper, "kd_null", None)
        ltf = getattr(stepper, "last_tactile_feedback", None)
        lrt = getattr(stepper, "last_reactive_telemetry", None)
        lbi = getattr(stepper, "last_balance_info", None)
        return (
            stepper.ap.copy(),
            stepper.ipos.copy(),
            stepper.iori.copy(),
            stepper.iti.copy(),
            stepper.ijnt.copy(),
            None if stepper._w_h_act is None else stepper._w_h_act.copy(),
            None if stepper._q_h_act is None else stepper._q_h_act.copy(),
            None if stepper._q_ti_seated is None else stepper._q_ti_seated.copy(),
            stepper._seated_gap_m,
            int(stepper._ix_contact_steps),
            int(stepper._th_ramp_step),
            float(stepper._epl_boost),
            float(stepper._sq_th_boost),
            float(stepper._sq_ix_boost),
            None if sb is None else sb._a_prev.copy(),
            None if sb is None else float(getattr(sb, "COM_Y_OFFSET_M", 0.0)),
            None if sb is None else sb.kd.copy(),
            float(getattr(stepper, "_calm_kp_p", 2400.0)),
            float(getattr(stepper, "_calm_kd_p", 0.0)),
            None if kd_null is None else kd_null.copy(),
            None if pre_keep is None else (pre_keep[0].copy(), pre_keep[1].copy()),
            dict(lbi) if isinstance(lbi, dict) else None,
            ltf,
            dict(lrt) if isinstance(lrt, dict) else None,
        )

    @staticmethod
    def _restore_pp_state(stepper: Any, state: tuple[Any, ...]) -> None:
        (
            ap,
            ipos,
            iori,
            iti,
            ijnt,
            w_h_act,
            q_h_act,
            q_ti_seated,
            seated_gap_m,
            ix_steps,
            th_step,
            epl_boost,
            sq_th,
            sq_ix,
            sb_a_prev,
            sb_com_y,
            sb_kd,
            calm_kp_p,
            calm_kd_p,
            kd_null,
            pre_keep,
            lbi,
            ltf,
            lrt,
        ) = state
        stepper.ap[:] = ap
        stepper.ipos[:] = ipos
        stepper.iori[:] = iori
        stepper.iti[:] = iti
        stepper.ijnt[:] = ijnt
        stepper._w_h_act = None if w_h_act is None else w_h_act.copy()
        stepper._q_h_act = None if q_h_act is None else q_h_act.copy()
        stepper._q_ti_seated = None if q_ti_seated is None else q_ti_seated.copy()
        stepper._seated_gap_m = seated_gap_m
        stepper._ix_contact_steps = int(ix_steps)
        stepper._th_ramp_step = int(th_step)
        stepper._epl_boost = float(epl_boost)
        stepper._sq_th_boost = float(sq_th)
        stepper._sq_ix_boost = float(sq_ix)
        if hasattr(stepper, "_calm_kp_p"):
            stepper._calm_kp_p = float(calm_kp_p)
        if hasattr(stepper, "_calm_kd_p"):
            stepper._calm_kd_p = float(calm_kd_p)
        if kd_null is not None and hasattr(stepper, "kd_null"):
            stepper.kd_null[:] = kd_null
        if hasattr(stepper, "_pre_keep"):
            stepper._pre_keep = (
                None
                if pre_keep is None
                else (pre_keep[0].copy(), pre_keep[1].copy())
            )
        if lbi is not None and hasattr(stepper, "last_balance_info"):
            stepper.last_balance_info = dict(lbi)
        if ltf is not None and hasattr(stepper, "last_tactile_feedback"):
            stepper.last_tactile_feedback = ltf
        if lrt is not None and hasattr(stepper, "last_reactive_telemetry"):
            stepper.last_reactive_telemetry = dict(lrt)
        sb = getattr(stepper, "stand_balance", None)
        if sb is not None:
            if sb_a_prev is not None:
                sb._a_prev[:] = sb_a_prev
            if sb_com_y is not None:
                sb.COM_Y_OFFSET_M = float(sb_com_y)
            if sb_kd is not None:
                sb.kd[:] = sb_kd

    def _resync_pick_place_from_history_or_data(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        if self._pp_stepper is None:
            return
        sim_t = float(data.time)
        if self._pp_uw_ctrl_history:
            self._pp_uw_ctrl_history = [
                entry for entry in self._pp_uw_ctrl_history if entry[0] <= sim_t + 1e-9
            ]
        if self._pp_uw_ctrl_history:
            grid_t, ctrl_h, state_before, state_after = self._pp_uw_ctrl_history[-1]
            dt_ctrl = float(model.opt.timestep) * max(1, int(self.policy_frame_skip))
            if sim_t <= grid_t + 1e-9:
                self._restore_pp_state(self._pp_stepper, state_after)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t < grid_t + dt_ctrl - 1e-9:
                self._restore_pp_state(self._pp_stepper, state_after)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t <= grid_t + dt_ctrl + 1e-9:
                self._restore_pp_state(self._pp_stepper, state_after)
                self._last_policy_ctrl = None
                self._last_policy_ctrl_time = None
                return
        self._pp_stepper.resync_from_data(model, data)

    def _ensure_pick_place_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any]:
        qp_mod, qp_gen = _get_fresh_qp()
        composer = _get_fresh_composer()
        is_uw = self._is_unwelded_pick_place_mode(self.play_mode)
        uw_mod: Any = None
        uw_gen = self._uw_mod_gen
        if is_uw:
            uw_mod, uw_gen = _get_fresh_unwelded()
        if self._qp_mod_gen != qp_gen or (is_uw and self._uw_mod_gen != uw_gen):
            self._qp_topology = None
            self._qp_controller = None
            self._pp_stepper = None
            self._pp_mode = ""
            self._qp_mod_gen = qp_gen
            self._uw_mod_gen = uw_gen
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if self._pp_mode != self.play_mode or (
            self._pp_start_time is not None
            and float(data.time) < float(self._pp_start_time) - 1e-9
        ):
            self._reset_qp_state()
        if (
            self._pp_slip_anchor_time is not None
            and float(data.time) < float(self._pp_slip_anchor_time) - 1e-9
        ):
            self._reset_pp_slip_state()
        if self._pp_stepper is None:
            tabletop_z = (
                composer.WORKBENCH_SURFACE_Z if self.include_workbench else None
            )
            stepper_cls = (
                uw_mod.UnweldedPickPlaceStepper
                if is_uw
                else qp_mod.WorkbenchPickPlaceStepper
            )
            if self.play_mode in ("physics_vial_to_tote_qp", "physics_unwelded_vial_to_tote_qp"):
                self._pp_stepper = stepper_cls.for_vial_to_tote(
                    model,
                    self._qp_topology,
                    data,
                    q_start=data.qpos[:ANTHRO_NQ].copy(),
                    tabletop_z=tabletop_z,
                )
            else:
                vial_pos = np.array([0.200, -0.415, 0.800], dtype=np.float64)
                place_obj = np.array([0.155, -0.460, 0.800], dtype=np.float64)
                if self.include_workbench and self.include_prop:
                    try:
                        vial_pos = data.body("prop_calibration_vial").xpos.copy()
                        zone_pos = data.site("workbench_prop_zone_site").xpos.copy()
                        place_obj = np.array(
                            [zone_pos[0], zone_pos[1], vial_pos[2]], dtype=np.float64
                        )
                    except KeyError:
                        pass
                self._pp_stepper = stepper_cls(
                    model,
                    self._qp_topology,
                    initial_vial=vial_pos,
                    place_object=place_obj,
                    q_start=data.qpos[:ANTHRO_NQ].copy(),
                    tabletop_z=tabletop_z,
                )
            self._pp_mode = self.play_mode
            self._pp_start_time = float(data.time)
            self._pp_uw_ctrl_history = []
            self._reset_pp_slip_state()
            self._reset_pp_contact_state()
            # Freshly initialized steppers at t == 0 already hold calibrated
            # hand background activations (a_f_bg); only resync when switching
            # modes mid-rollout so a_f_bg is never clobbered at t = 0.
            self._qp_resync_controller = float(data.time) > 1e-9
        if self._qp_resync_controller:
            self._resync_pick_place_from_history_or_data(model, data)
            self._qp_resync_controller = False
        return qp_mod, self._pp_stepper

    def _update_pick_place_telemetry(
        self,
        qp_mod: Any,
        stepper: Any,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        phase_name: str,
        target_wrist: np.ndarray,
        *,
        record_sample: bool = True,
    ) -> None:
        self._qp_wrist_error_mm = (
            float(np.linalg.norm(target_wrist - data.body("lunate_l").xpos)) * 1000.0
        )
        self._pp_phase = phase_name
        retained = False
        try:
            sample = qp_mod.collect_pick_place_contacts(model, data).pinch_sample()
            retained = bool(
                sample.finite
                and float(sample.thumb_normal_force_n) >= 1e-5
                and float(sample.index_normal_force_n) >= 1e-5
            )
        except KeyError:
            retained = False
        self._pp_grasp_retained = retained

        sim_t = float(data.time)
        try:
            tactile_fb = (
                stepper.read_tactile_feedback(model, data)
                if stepper is not None and hasattr(stepper, "read_tactile_feedback")
                else qp_mod.read_hand_tactile_feedback(model, data)
            )
        except KeyError:
            self._pp_thumb_force_n = None
            self._pp_index_force_n = None
            self._pp_max_shear_ratio = None
        else:
            if tactile_fb.finite:
                self._pp_thumb_force_n = float(tactile_fb.thumb_normal_force_n)
                self._pp_index_force_n = float(tactile_fb.index_normal_force_n)
                self._pp_max_shear_ratio = float(tactile_fb.max_shear_ratio)
            else:
                self._pp_thumb_force_n = None
                self._pp_index_force_n = None
                self._pp_max_shear_ratio = None

        if record_sample and self._pp_reactive_samples:
            self._pp_reactive_samples = [
                sample for sample in self._pp_reactive_samples if sample[0] <= sim_t + 1e-9
            ]

        if phase_name in ("hover", "pre_grasp"):
            if record_sample:
                self._pp_reactive_samples = None
            self._pp_reactive_squeeze_boost_n = 0.0
            self._pp_reactive_active = False
        elif record_sample and stepper is not None:
            rtel = getattr(stepper, "last_reactive_telemetry", None) or {}
            boost_val = float(rtel.get("reactive_squeeze_boost_n", 0.0))
            active_val = bool(rtel.get("reactive_active", False))
            if not math.isfinite(boost_val):
                boost_val = 0.0
            self._pp_reactive_squeeze_boost_n = boost_val
            self._pp_reactive_active = active_val
            # Control is computed in on_pre_step before mj_step advances data.time,
            # so stamp the reactive sample at the post-step time where it first takes effect.
            sample_t = sim_t + float(model.opt.timestep)
            if self._pp_reactive_samples is None:
                self._pp_reactive_samples = []
            if (
                self._pp_reactive_samples
                and abs(self._pp_reactive_samples[-1][0] - sample_t) <= 1e-9
            ):
                self._pp_reactive_samples[-1] = (sample_t, boost_val, active_val)
            else:
                self._pp_reactive_samples.append((sample_t, boost_val, active_val))
        else:
            matching_reactive = (
                [s for s in self._pp_reactive_samples if s[0] <= sim_t + 1e-9]
                if self._pp_reactive_samples
                else []
            )
            if matching_reactive:
                _, boost_val, active_val = matching_reactive[-1]
                self._pp_reactive_squeeze_boost_n = float(boost_val)
                self._pp_reactive_active = bool(active_val)
            else:
                self._pp_reactive_squeeze_boost_n = 0.0
                self._pp_reactive_active = False

        if record_sample and self._pp_slip_samples:
            self._pp_slip_samples = [
                (t, s) for t, s in self._pp_slip_samples if t <= sim_t + 1e-9
            ]

        if phase_name in ("hover", "pre_grasp", "pinch_close"):
            if record_sample:
                self._reset_pp_slip_state()
                if stepper is not None:
                    stepper._q_ti_seated = None
                    if phase_name == "hover":
                        stepper._w_h_act = None
                        stepper._q_h_act = None
            else:
                self._pp_wrist_local_slip_mm = None
                self._pp_peak_wrist_local_slip_mm = None
                if (
                    stepper is not None
                    and phase_name in ("hover", "pre_grasp")
                    and hasattr(stepper, "_clear_reactive_state")
                ):
                    stepper._clear_reactive_state()
        elif phase_name in ("lift", "hold", "transport"):
            if (
                record_sample
                and self._pp_slip_anchor_time is not None
                and sim_t < float(self._pp_slip_anchor_time) - 1e-9
            ):
                self._reset_pp_slip_state()
            matching_slip = (
                [s for t, s in self._pp_slip_samples if t <= sim_t + 1e-9]
                if self._pp_slip_samples
                else []
            )
            try:
                cur_offset = qp_mod.compute_wrist_local_offset(
                    data.body("prop_calibration_vial").xpos,
                    data.body("lunate_l").xpos,
                    data.body("lunate_l").xmat,
                )
            except KeyError:
                self._pp_wrist_local_slip_mm = None
            else:
                if self._pp_slip_reference is None and record_sample:
                    self._pp_slip_reference = cur_offset.copy()
                    self._pp_slip_anchor_time = sim_t
                if self._pp_slip_reference is not None and (
                    self._pp_slip_anchor_time is None
                    or sim_t >= float(self._pp_slip_anchor_time) - 1e-9
                ):
                    slip_mm = (
                        float(np.linalg.norm(cur_offset - self._pp_slip_reference))
                        * 1000.0
                    )
                    if math.isfinite(slip_mm):
                        self._pp_wrist_local_slip_mm = slip_mm
                        if self._pp_slip_samples is None:
                            self._pp_slip_samples = []
                        if record_sample:
                            if (
                                self._pp_slip_samples
                                and abs(self._pp_slip_samples[-1][0] - sim_t) <= 1e-9
                            ):
                                self._pp_slip_samples[-1] = (sim_t, slip_mm)
                            else:
                                self._pp_slip_samples.append((sim_t, slip_mm))
                            matching_slip = [
                                s for t, s in self._pp_slip_samples if t <= sim_t + 1e-9
                            ]
                        peak_vals = list(matching_slip)
                        peak_vals.append(slip_mm)
                        self._pp_peak_wrist_local_slip_mm = max(peak_vals)
                else:
                    self._pp_wrist_local_slip_mm = None
                    self._pp_peak_wrist_local_slip_mm = (
                        max(matching_slip) if matching_slip else None
                    )
        else:
            matching_slip = (
                [s for t, s in self._pp_slip_samples if t <= sim_t + 1e-9]
                if self._pp_slip_samples
                else []
            )
            self._pp_wrist_local_slip_mm = None
            self._pp_peak_wrist_local_slip_mm = (
                max(matching_slip) if matching_slip else None
            )

    @staticmethod
    def _capture_bm_state(stepper: Any) -> tuple[Any, ...]:
        sb = getattr(stepper, "stand_balance", None)
        live_pel = getattr(stepper, "_live_pel_qpos", None)
        lbi = getattr(stepper, "last_balance_info", None)
        q_split = getattr(stepper, "_q_grsp_split_start", None)
        lbt = getattr(stepper, "last_bilateral_tactile", None)
        return (
            stepper.controller._int_err.copy(),
            stepper.controller._a_prev.copy(),
            float(getattr(stepper, "_xc", 0.0)),
            float(getattr(stepper, "_yc", 0.0)),
            float(getattr(stepper, "_dw_r", 0.0)),
            float(getattr(stepper, "_dw_l", 0.0)),
            float(getattr(stepper, "_dz_sag", 0.0)),
            float(getattr(stepper, "_dz_diff", 0.0)),
            float(getattr(stepper, "_load_filt", 0.0)),
            float(getattr(stepper, "_peak_load_hold", 0.0)),
            getattr(stepper, "_lower_freeze_alpha", None),
            bool(getattr(stepper, "_both_seated", False)),
            None if getattr(stepper, "_q_rel_start", None) is None else stepper._q_rel_start.copy(),
            None if getattr(stepper, "_q_last_cmd", None) is None else stepper._q_last_cmd.copy(),
            dict(getattr(stepper, "last_tactile_centering", {}) or {}),
            None if sb is None else sb._a_prev.copy(),
            float(getattr(stepper, "_nr_f", 0.0)),
            float(getattr(stepper, "_nl_f", 0.0)),
            float(getattr(stepper, "_fx_f", 0.0)),
            float(getattr(stepper, "_fy_f", 0.0)),
            int(getattr(stepper, "_seated_steps", 0)),
            getattr(stepper, "_lower_freeze_step", None),
            getattr(stepper, "_dz_sag_freeze", None),
            None if q_split is None else q_split.copy(),
            None if sb is None else float(getattr(sb, "COM_Y_OFFSET_M", 0.0)),
            None if sb is None else sb.kd.copy(),
            None if live_pel is None else live_pel.copy(),
            dict(lbi) if isinstance(lbi, dict) else None,
            dict(lbt) if isinstance(lbt, dict) else None,
        )

    @staticmethod
    def _restore_bm_state(stepper: Any, state: tuple[Any, ...]) -> None:
        (
            int_err,
            ap,
            xc,
            yc,
            dw_r,
            dw_l,
            dz_sag,
            dz_diff,
            load_filt,
            pk_hold,
            freeze_alpha,
            both_seated,
            q_rel_start,
            q_last_cmd,
            last_tc,
            sb_a_prev,
            nr_f,
            nl_f,
            fx_f,
            fy_f,
            seated_steps,
            freeze_step,
            dz_sag_freeze,
            q_split,
            sb_com_y,
            sb_kd,
            live_pel,
            lbi,
            lbt,
        ) = state
        stepper.controller._int_err[:] = int_err
        stepper.controller._a_prev[:] = ap
        stepper._xc = float(xc)
        stepper._yc = float(yc)
        stepper._dw_r = float(dw_r)
        stepper._dw_l = float(dw_l)
        stepper._dz_sag = float(dz_sag)
        stepper._dz_diff = float(dz_diff)
        stepper._load_filt = float(load_filt)
        stepper._peak_load_hold = float(pk_hold)
        stepper._lower_freeze_alpha = freeze_alpha
        stepper._both_seated = bool(both_seated)
        stepper._q_rel_start = None if q_rel_start is None else q_rel_start.copy()
        stepper._q_last_cmd = None if q_last_cmd is None else q_last_cmd.copy()
        if hasattr(stepper, "_nr_f"):
            stepper._nr_f = float(nr_f)
        if hasattr(stepper, "_nl_f"):
            stepper._nl_f = float(nl_f)
        if hasattr(stepper, "_fx_f"):
            stepper._fx_f = float(fx_f)
        if hasattr(stepper, "_fy_f"):
            stepper._fy_f = float(fy_f)
        if hasattr(stepper, "_seated_steps"):
            stepper._seated_steps = int(seated_steps)
        if hasattr(stepper, "_lower_freeze_step"):
            stepper._lower_freeze_step = freeze_step
        if hasattr(stepper, "_dz_sag_freeze"):
            stepper._dz_sag_freeze = dz_sag_freeze
        if hasattr(stepper, "_q_grsp_split_start"):
            stepper._q_grsp_split_start = None if q_split is None else q_split.copy()
        if last_tc:
            stepper.last_tactile_centering = dict(last_tc)
        if lbt is not None and hasattr(stepper, "last_bilateral_tactile"):
            stepper.last_bilateral_tactile = dict(lbt)
        if live_pel is not None and hasattr(stepper, "_live_pel_qpos"):
            stepper._live_pel_qpos = live_pel.copy()
        if lbi is not None and hasattr(stepper, "last_balance_info"):
            stepper.last_balance_info = dict(lbi)
        sb = getattr(stepper, "stand_balance", None)
        if sb is not None:
            if sb_a_prev is not None:
                sb._a_prev[:] = sb_a_prev
            if sb_com_y is not None:
                sb.COM_Y_OFFSET_M = float(sb_com_y)
            if sb_kd is not None:
                sb.kd[:] = sb_kd

    def _ensure_bimanual_tote_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any]:
        qp_mod, qp_gen = _get_fresh_qp()
        bm_mod, bm_gen = _get_fresh_bimanual()
        composer = _get_fresh_composer()
        is_uw = self._is_unwelded_bimanual_mode(self.play_mode)
        uw_mod: Any = None
        uw_gen = self._uw_mod_gen
        if is_uw:
            uw_mod, uw_gen = _get_fresh_unwelded()
        if (
            self._qp_mod_gen != qp_gen
            or self._bm_mod_gen != bm_gen
            or (is_uw and self._uw_mod_gen != uw_gen)
        ):
            self._qp_topology = None
            self._bm_stepper = None
            self._bm_mode = ""
            self._qp_mod_gen = qp_gen
            self._bm_mod_gen = bm_gen
            self._uw_mod_gen = uw_gen
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if self._bm_mode != self.play_mode or (
            self._bm_start_time is not None
            and float(data.time) < float(self._bm_start_time) - 1e-9
        ):
            self._reset_bimanual_state()
        if self._bm_stepper is None:
            tabletop_z = (
                composer.WORKBENCH_SURFACE_Z if self.include_workbench else None
            )
            stepper_cls = (
                uw_mod.UnweldedBimanualToteStepper if is_uw else bm_mod.BimanualToteStepper
            )
            self._bm_stepper = stepper_cls.from_scene_data(
                model,
                self._qp_topology,
                data,
                q_start=data.qpos[:ANTHRO_NQ].copy(),
                tabletop_z=tabletop_z,
            )
            self._bm_mode = self.play_mode
            self._bm_start_time = float(data.time)
            try:
                self._bm_tote_init_pos = data.body("tote_calibration_tote").xpos.copy()
            except KeyError:
                self._bm_tote_init_pos = None
            self._qp_resync_controller = True
        if self._qp_resync_controller:
            self._resync_bimanual_from_history_or_data(model, data)
            self._qp_resync_controller = False
        return bm_mod, self._bm_stepper

    def _resync_bimanual_from_history_or_data(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        if self._bm_stepper is None:
            return
        sim_t = float(data.time)
        if self._bm_ctrl_history:
            self._bm_ctrl_history = [
                entry for entry in self._bm_ctrl_history if entry[0] <= sim_t + 1e-9
            ]
        if self._bm_ctrl_history:
            grid_t, ctrl_h, state_before, state_after = self._bm_ctrl_history[-1]
            dt_ctrl = float(model.opt.timestep) * max(1, int(self.policy_frame_skip))
            if sim_t <= grid_t + 1e-9:
                self._restore_bm_state(self._bm_stepper, state_after)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t < grid_t + dt_ctrl - 1e-9:
                self._restore_bm_state(self._bm_stepper, state_after)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t <= grid_t + dt_ctrl + 1e-9:
                self._restore_bm_state(self._bm_stepper, state_after)
                self._last_policy_ctrl = None
                self._last_policy_ctrl_time = None
                return
        self._bm_stepper.resync_from_data(model, data)

    def _update_bimanual_telemetry(
        self,
        bm_mod: Any,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        phase_name: str,
        target_wrists: dict[str, np.ndarray],
    ) -> None:
        self._bm_phase = phase_name
        err_r = (
            float(np.linalg.norm(target_wrists["lunate_r"] - data.body("lunate_r").xpos))
            * 1000.0
        )
        err_l = (
            float(np.linalg.norm(target_wrists["lunate_l"] - data.body("lunate_l").xpos))
            * 1000.0
        )
        self._qp_wrist_error_mm = max(err_r, err_l)
        snap = bm_mod.collect_bimanual_tote_contacts(model, data)
        if snap.finite:
            self._bm_right_force_n = float(snap.right_hand_tote_force_n)
            self._bm_left_force_n = float(snap.left_hand_tote_force_n)
            self._bm_grasp_retained = bool(
                snap.right_hand_tote_force_n >= 0.5 and snap.left_hand_tote_force_n >= 0.5
            )
        else:
            self._bm_right_force_n = None
            self._bm_left_force_n = None
            self._bm_grasp_retained = False
        if self._bm_tote_init_pos is not None:
            try:
                tote_now = data.body("tote_calibration_tote").xpos
                self._bm_tote_lift_mm = (
                    float(tote_now[2] - self._bm_tote_init_pos[2]) * 1000.0
                )
                self._bm_tote_shift_mm = (
                    float(tote_now[0] - self._bm_tote_init_pos[0]) * 1000.0
                )
            except KeyError:
                self._bm_tote_lift_mm = None
                self._bm_tote_shift_mm = None
        else:
            self._bm_tote_lift_mm = None
            self._bm_tote_shift_mm = None
        tc = getattr(self._bm_stepper, "last_tactile_centering", None)
        if isinstance(tc, dict):
            self._bm_tactile_xc_mm = float(tc.get("xc_mm", 0.0))
            self._bm_tactile_yc_mm = float(tc.get("yc_mm", 0.0))
            self._bm_tactile_dw_r_mm = float(tc.get("dw_r_mm", 0.0))
            self._bm_tactile_dw_l_mm = float(tc.get("dw_l_mm", 0.0))
            self._bm_tactile_dz_sag_mm = float(tc.get("dz_sag_mm", 0.0))
            self._bm_tactile_dz_diff_mm = float(tc.get("dz_diff_mm", 0.0))
            self._bm_right_tip_load_n = float(tc.get("right_tip_load_n", 0.0))
            self._bm_left_tip_load_n = float(tc.get("left_tip_load_n", 0.0))
            self._bm_both_seated = bool(tc.get("both_seated", False))
        else:
            self._bm_tactile_xc_mm = None
            self._bm_tactile_yc_mm = None
            self._bm_tactile_dw_r_mm = None
            self._bm_tactile_dw_l_mm = None
            self._bm_tactile_dz_sag_mm = None
            self._bm_tactile_dz_diff_mm = None
            self._bm_right_tip_load_n = None
            self._bm_left_tip_load_n = None
            self._bm_both_seated = False

    def _compute_bimanual_tote_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, dt_ctrl: float
    ) -> np.ndarray:
        bm_mod, stepper = self._ensure_bimanual_tote_qp(model, data)
        t0 = 0.0 if self._bm_start_time is None else float(self._bm_start_time)
        elapsed = max(0.0, float(data.time) - t0)
        ctrl_step = max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        grid_t = t0 + float(ctrl_step) * dt_ctrl
        state_before = self._capture_bm_state(stepper)
        ctrl, phase_name, target_wrists = stepper.step_at(
            model, data, ctrl_step, dt_ctrl
        )
        state_after = self._capture_bm_state(stepper)
        if self._bm_ctrl_history is None:
            self._bm_ctrl_history = []
        self._bm_ctrl_history = [
            entry for entry in self._bm_ctrl_history if entry[0] < grid_t - 1e-9
        ]
        self._bm_ctrl_history.append(
            (float(grid_t), ctrl.copy(), state_before, state_after)
        )
        if len(self._bm_ctrl_history) > 2000:
            del self._bm_ctrl_history[: len(self._bm_ctrl_history) - 2000]
        self._update_bimanual_telemetry(
            bm_mod, model, data, phase_name, target_wrists
        )
        return ctrl

    def _ensure_balance_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any]:
        qp_mod, qp_gen = _get_fresh_qp()
        bal_mod, bal_gen = _get_fresh_balance()
        if self._qp_mod_gen != qp_gen or self._bal_mod_gen != bal_gen:
            self._qp_topology = None
            self._bal_controller = None
            self._qp_mod_gen = qp_gen
            self._bal_mod_gen = bal_gen
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if (
            self._bal_start_time is not None
            and float(data.time) < float(self._bal_start_time) - 1e-9
        ):
            self._reset_balance_state()
        if self._bal_controller is None:
            self._bal_controller = bal_mod.UnweldedStandBalanceController(
                model, self._qp_topology
            )
            self._bal_start_time = float(data.time)
            self._bal_controller.reset(
                tonic=self.tonic_level, start_time=self._bal_start_time
            )
            self._qp_resync_controller = True
        if self._qp_resync_controller:
            self._bal_controller.resync_from_data(model, data)
            self._qp_resync_controller = False
        return bal_mod, self._bal_controller

    def _compute_balance_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> np.ndarray:
        _bal_mod, controller = self._ensure_balance_qp(model, data)
        ctrl, _ = controller.compute_ctrl(model, data)
        return ctrl

    def _ensure_chained_workflow_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any]:
        qp_mod, qp_gen = _get_fresh_qp()
        uw_mod, uw_gen = _get_fresh_unwelded()
        composer = _get_fresh_composer()
        if self._qp_mod_gen != qp_gen or self._uw_mod_gen != uw_gen:
            self._qp_topology = None
            self._ch_stepper = None
            self._qp_mod_gen = qp_gen
            self._uw_mod_gen = uw_gen
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if (
            self._ch_start_time is not None
            and float(data.time) < float(self._ch_start_time) - 1e-9
        ):
            self._reset_chained_state()
        if self._ch_stepper is None:
            tabletop_z = (
                composer.WORKBENCH_SURFACE_Z if self.include_workbench else None
            )
            self._ch_stepper = uw_mod.UnweldedChainedWorkflowStepper(
                model,
                self._qp_topology,
                data,
                tabletop_z=tabletop_z,
            )
            self._ch_start_time = float(data.time)
            self._ch_stepper.reset_state(start_time=self._ch_start_time)
            self._ch_ctrl_history = []
            # Preserve calibrated Stage 1 a_f_bg initialization at t == 0; only
            # resync from live MjData when entering mid-rollout (data.time > 0).
            self._qp_resync_controller = float(data.time) > 1e-9
        if self._qp_resync_controller:
            self._resync_chained_from_history_or_data(model, data)
            self._qp_resync_controller = False
        return uw_mod, self._ch_stepper

    def _resync_chained_from_history_or_data(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        if self._ch_stepper is None:
            return
        sim_t = float(data.time)
        dt_ctrl = float(model.opt.timestep) * max(1, int(self.policy_frame_skip))
        if self._ch_ctrl_history:
            self._ch_ctrl_history = [
                entry for entry in self._ch_ctrl_history if entry[0] <= sim_t + 1e-9
            ]
        if self._ch_ctrl_history:
            grid_t, ctrl_h, state_before, state_after = self._ch_ctrl_history[-1]
            if sim_t <= grid_t + 1e-9:
                self._ch_stepper.restore_state(state_after)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t < grid_t + dt_ctrl - 1e-9:
                self._ch_stepper.restore_state(state_after)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t <= grid_t + dt_ctrl + 1e-9:
                self._ch_stepper.restore_state(state_after)
                self._last_policy_ctrl = None
                self._last_policy_ctrl_time = None
                return
        t0 = 0.0 if self._ch_start_time is None else float(self._ch_start_time)
        elapsed = max(0.0, sim_t - t0)
        ctrl_step = (
            0
            if elapsed <= 1e-9 or dt_ctrl <= 0.0
            else max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        )
        self._ch_stepper.resync_from_data(model, data, global_ctrl_step=ctrl_step)

    def _update_chained_telemetry(self, info: dict[str, Any]) -> None:
        self._ch_stage = int(info.get("stage", 0))
        self._ch_phase = str(info.get("full_phase_name", "") or "")
        self._ch_vial_inside_cavity = bool(info.get("vial_inside_cavity", False))
        v_up = info.get("vial_upright_cos")
        t_up = info.get("tote_upright_cos")
        t_lift = info.get("tote_lift_mm")
        t_shift = info.get("tote_shift_x_mm")
        th_f = info.get("thumb_force_n")
        ix_f = info.get("index_force_n")
        rh_f = info.get("right_hand_tote_force_n")
        lh_f = info.get("left_hand_tote_force_n")
        rt_f = info.get("right_tip_load_n")
        lt_f = info.get("left_tip_load_n")
        self._ch_vial_upright_cos = None if v_up is None else float(v_up)
        self._ch_tote_upright_cos = None if t_up is None else float(t_up)
        self._ch_tote_airborne = bool(info.get("tote_airborne", False))
        self._ch_tote_lift_mm = None if t_lift is None else float(t_lift)
        self._ch_tote_shift_mm = None if t_shift is None else float(t_shift)
        self._ch_grasp_retained = bool(
            info.get(
                "active_grasp_retained",
                info.get("bilateral_grasp_retained", False),
            )
        )
        self._ch_thumb_force_n = None if th_f is None else float(th_f)
        self._ch_index_force_n = None if ix_f is None else float(ix_f)
        self._ch_right_hand_force_n = None if rh_f is None else float(rh_f)
        self._ch_left_hand_force_n = None if lh_f is None else float(lh_f)
        self._ch_right_tip_load_n = None if rt_f is None else float(rt_f)
        self._ch_left_tip_load_n = None if lt_f is None else float(lt_f)

    def _compute_chained_workflow_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, dt_ctrl: float
    ) -> np.ndarray:
        _uw_mod, stepper = self._ensure_chained_workflow_qp(model, data)
        t0 = 0.0 if self._ch_start_time is None else float(self._ch_start_time)
        elapsed = max(0.0, float(data.time) - t0)
        ctrl_step = max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        grid_t = t0 + float(ctrl_step) * dt_ctrl
        state_before = stepper.capture_state()
        ctrl, info = stepper.step_at(model, data, ctrl_step, dt_ctrl)
        state_after = stepper.capture_state()
        if self._ch_ctrl_history is None:
            self._ch_ctrl_history = []
        self._ch_ctrl_history = [
            entry for entry in self._ch_ctrl_history if entry[0] < grid_t - 1e-9
        ]
        self._ch_ctrl_history.append(
            (float(grid_t), ctrl.copy(), state_before, state_after)
        )
        if len(self._ch_ctrl_history) > 3500:
            del self._ch_ctrl_history[: len(self._ch_ctrl_history) - 3500]
        self._update_chained_telemetry(info)
        return ctrl

    def _ensure_bipedal_step_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any]:
        qp_mod, qp_gen = _get_fresh_qp()
        step_mod, step_gen = _get_fresh_step()
        if self._qp_mod_gen != qp_gen or self._st_mod_gen != step_gen:
            self._qp_topology = None
            self._st_controller = None
            self._qp_mod_gen = qp_gen
            self._st_mod_gen = step_gen
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if (
            self._st_start_time is not None
            and float(data.time) < float(self._st_start_time) - 1e-9
        ) or (self._st_mode and self._st_mode != self.play_mode):
            self._reset_step_state()
        if self._st_controller is None:
            if self.play_mode == "physics_unwelded_yaw_turn_qp":
                self._st_controller = step_mod.UnweldedBipedalStepController(
                    model,
                    self._qp_topology,
                    data_ref=data,
                    num_steps=6,
                    stride_scale=0.68,
                    recover_steps=200,
                    heading_frame=True,
                    preserve_stance_width=True,
                    target_yaw_deg=-25.0,
                )
            elif self.play_mode == "physics_unwelded_lunar_step_qp":
                self._st_controller = step_mod.UnweldedBipedalStepController(
                    model,
                    self._qp_topology,
                    data_ref=data,
                    num_steps=4,
                    stride_scale=0.60,
                    recover_steps=200,
                    heading_frame=True,
                    preserve_stance_width=True,
                    gravity_scale_gains=True,
                    friction_coeff=0.70,
                    first_shift_steps=125,
                    transfer_shift_steps=135,
                    swing_steps=60,
                )
            elif self.play_mode in (
                "physics_unwelded_bipedal_step_neural",
                "physics_unwelded_lunar_step_neural",
                "physics_unwelded_martian_step_neural",
            ):
                from tools.anthro.studio import neural_task_controller as ntc

                if self.play_mode == "physics_unwelded_lunar_step_neural":
                    pol_key = "bipedal_step_moon"
                elif self.play_mode == "physics_unwelded_martian_step_neural":
                    pol_key = "bipedal_step_mars"
                else:
                    pol_key = "bipedal_step"
                pol_rel = ntc.PROMOTED_STUDIO_NEURAL_POLICIES[pol_key]
                pol_path = resolve_policy_rel_path(pol_rel, REPO_ROOT)
                if pol_path is None:
                    raise FileNotFoundError(
                        f"Promoted neural bipedal policy not found: {pol_rel}"
                    )
                self._st_controller = ntc.NeuralTaskController(
                    model,
                    data,
                    task="bipedal_step",
                    policy_path=pol_path,
                    gravity_g=float(self.gravity_g),
                )
            else:
                self._st_controller = step_mod.UnweldedBipedalStepController(
                    model,
                    self._qp_topology,
                    data_ref=data,
                )
            self._st_mode = self.play_mode
            self._st_start_time = float(data.time)
            self._st_controller.reset(tonic=self.tonic_level, data=data)
            self._st_ctrl_history = []
            self._qp_resync_controller = float(data.time) > 1e-9
        if self._qp_resync_controller:
            self._resync_step_from_history_or_data(model, data)
            self._qp_resync_controller = False
        return step_mod, self._st_controller

    def _resync_step_from_history_or_data(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        if self._st_controller is None:
            return
        sim_t = float(data.time)
        dt_ctrl = float(model.opt.timestep) * max(1, int(self.policy_frame_skip))
        if self._st_ctrl_history:
            self._st_ctrl_history = [
                entry for entry in self._st_ctrl_history if entry[0] <= sim_t + 1e-9
            ]
        if self._st_ctrl_history:
            grid_t, ctrl_h, state_before, state_after = self._st_ctrl_history[-1]
            if sim_t <= grid_t + 1e-9:
                self._st_controller.restore_state(state_after)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t < grid_t + dt_ctrl - 1e-9:
                self._st_controller.restore_state(state_after)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t <= grid_t + dt_ctrl + 1e-9:
                self._st_controller.restore_state(state_after)
                self._last_policy_ctrl = None
                self._last_policy_ctrl_time = None
                return
        t0 = 0.0 if self._st_start_time is None else float(self._st_start_time)
        elapsed = max(0.0, sim_t - t0)
        ctrl_step = (
            0
            if elapsed <= 1e-9 or dt_ctrl <= 0.0
            else max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        )
        self._st_controller.resync_from_data(model, data, global_ctrl_step=ctrl_step)

    def _update_step_telemetry(self, info: dict[str, Any]) -> None:
        self._st_phase = str(info.get("step_phase", "") or "")
        self._st_step_index = int(info.get("step_index", 0))
        self._st_completed_steps = int(info.get("completed_steps", 0))
        self._st_support_leg = str(info.get("support_leg", "") or "")
        self._st_swing_leg = str(info.get("swing_leg", "") or "")
        r_clr = info.get("r_foot_clearance_mm")
        l_clr = info.get("l_foot_clearance_mm")
        sw_clr = info.get("swing_foot_clearance_mm")
        fwd = info.get("forward_progress_m")
        cfwd = info.get("com_forward_progress_m")
        self._st_r_clr_mm = None if r_clr is None else float(r_clr)
        self._st_l_clr_mm = None if l_clr is None else float(l_clr)
        self._st_sw_clr_mm = None if sw_clr is None else float(sw_clr)
        self._st_fwd_prog_m = None if fwd is None else float(fwd)
        self._st_com_fwd_prog_m = None if cfwd is None else float(cfwd)
        pyaw = info.get("pelvis_yaw_deg")
        swidth = info.get("stance_width_mm")
        self._st_pelvis_yaw_deg = 0.0 if pyaw is None else float(pyaw)
        self._st_stance_width_mm = None if swidth is None else float(swidth)

    def _ensure_loco_manip_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any]:
        qp_mod, qp_gen = _get_fresh_qp()
        lm_mod, lm_gen = _get_fresh_loco_manip()
        if self._qp_mod_gen != qp_gen or self._lm_mod_gen != lm_gen:
            self._qp_topology = None
            self._lm_stepper = None
            self._qp_mod_gen = qp_gen
            self._lm_mod_gen = lm_gen
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if (
            self._lm_start_time is not None
            and float(data.time) < float(self._lm_start_time) - 1e-9
        ):
            self._reset_loco_manip_state()
        if self._lm_stepper is None:
            self._lm_stepper = lm_mod.UnweldedLocoManipStepper(
                model,
                self._qp_topology,
                data,
                task="tabletop",
            )
            self._lm_start_time = float(data.time)
            self._lm_stepper.reset(tonic=self.tonic_level, data=data)
            self._lm_ctrl_history = []
            self._qp_resync_controller = float(data.time) > 1e-9
        if self._qp_resync_controller:
            self._resync_loco_manip_from_history_or_data(model, data)
            self._qp_resync_controller = False
        return lm_mod, self._lm_stepper

    def _resync_loco_manip_from_history_or_data(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        if self._lm_stepper is None:
            return
        sim_t = float(data.time)
        dt_ctrl = float(model.opt.timestep) * max(1, int(self.policy_frame_skip))
        if self._lm_ctrl_history:
            self._lm_ctrl_history = [
                entry for entry in self._lm_ctrl_history if entry[0] <= sim_t + 1e-9
            ]
        if self._lm_ctrl_history:
            grid_t, ctrl_h, _state_before, state_after = self._lm_ctrl_history[-1]
            if sim_t < grid_t + dt_ctrl - 1e-9:
                self._lm_stepper.restore_state(state_after)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t <= grid_t + dt_ctrl + 1e-9:
                self._lm_stepper.restore_state(state_after)
                self._last_policy_ctrl = None
                self._last_policy_ctrl_time = None
                return

    def _update_loco_manip_telemetry(self, info: dict[str, Any]) -> None:
        raw_stage = info.get("stage", 0)
        if raw_stage == "approach_walk":
            self._lm_stage = 1
        elif raw_stage == "post_walk_manip":
            self._lm_stage = 2
        elif isinstance(raw_stage, int):
            self._lm_stage = raw_stage
        else:
            self._lm_stage = 0
        self._lm_phase = str(info.get("phase", "") or "")
        self._lm_grasp_retained = bool(info.get("grasp_retained", False))
        gerr = info.get("goal_xy_error_mm")
        self._lm_goal_xy_err_mm = None if gerr is None else float(gerr)
        pyaw = info.get("pelvis_yaw_deg")
        swidth = info.get("stance_width_mm")
        self._st_pelvis_yaw_deg = 0.0 if pyaw is None else float(pyaw)
        self._st_stance_width_mm = None if swidth is None else float(swidth)

    def _compute_loco_manip_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, dt_ctrl: float
    ) -> np.ndarray:
        _lm_mod, stepper = self._ensure_loco_manip_qp(model, data)
        t0 = 0.0 if self._lm_start_time is None else float(self._lm_start_time)
        elapsed = max(0.0, float(data.time) - t0)
        ctrl_step = max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        grid_t = t0 + float(ctrl_step) * dt_ctrl
        state_before = stepper.capture_state()
        ctrl, info = stepper.step_at(model, data, ctrl_step, dt_ctrl)
        state_after = stepper.capture_state()
        if self._lm_ctrl_history is None:
            self._lm_ctrl_history = []
        self._lm_ctrl_history = [
            entry for entry in self._lm_ctrl_history if entry[0] < grid_t - 1e-9
        ]
        self._lm_ctrl_history.append(
            (float(grid_t), ctrl.copy(), state_before, state_after)
        )
        if len(self._lm_ctrl_history) > 3500:
            del self._lm_ctrl_history[: len(self._lm_ctrl_history) - 3500]
        self._update_loco_manip_telemetry(info)
        return ctrl

    def _sports_dt_ctrl(self, model: mujoco.MjModel) -> float:
        if self.play_mode in (
            "physics_unwelded_tennis_rally_qp",
            "physics_unwelded_tennis_rally_neural",
        ):
            return float(model.opt.timestep) * 10
        return float(model.opt.timestep) * max(1, int(self.policy_frame_skip))

    def _ensure_sports_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any, Any]:
        qp_mod, qp_gen = _get_fresh_qp()
        safety_mod, _ = _get_fresh_safety_rig()
        if self.play_mode in (
            "physics_unwelded_soccer_goalie_qp",
            "physics_unwelded_soccer_goalie_neural",
        ):
            sp_mod, sp_gen = _get_fresh_soccer()
        else:
            sp_mod, sp_gen = _get_fresh_tennis()
        if (
            self._qp_mod_gen != qp_gen
            or self._sp_mod_gen != sp_gen
            or self._sp_mode != self.play_mode
        ):
            self._qp_topology = None
            self._sp_controller = None
            self._sp_monitor = None
            self._qp_mod_gen = qp_gen
            self._sp_mod_gen = sp_gen
            self._sp_mode = self.play_mode
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if (
            self._sp_start_time is not None
            and float(data.time) < float(self._sp_start_time) - 1e-9
        ):
            self._reset_sports_state()
            self._sp_mode = self.play_mode
        if self._sp_controller is None:
            cfg = (
                self._sp_rig_cfg
                if self._sp_rig_cfg is not None
                else self._build_sports_rig_config()
            )
            self._sp_rig_cfg = cfg
            d_ref = mujoco.MjData(model)
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_ref, 0)
            mujoco.mj_forward(model, d_ref)
            if self.play_mode == "physics_unwelded_soccer_goalie_qp":
                self._sp_controller = sp_mod.UnweldedSoccerGoalieController(
                    model, self._qp_topology, data_ref=d_ref
                )
            elif self.play_mode == "physics_unwelded_soccer_goalie_neural":
                from tools.anthro.studio import neural_task_controller as ntc

                pol_rel = ntc.PROMOTED_STUDIO_NEURAL_POLICIES["soccer_goalie"]
                self._sp_controller = ntc.NeuralTaskController(
                    model,
                    d_ref,
                    task="soccer_goalie",
                    policy_path=REPO_ROOT / pol_rel,
                    gravity_g=1.0,
                    total_steps=320,
                )
                shot0 = sp_mod.build_default_soccer_shots()[0]
                self._sp_controller.obs_builder.launch_time_s = float(
                    shot0.launch_time_s
                )
            elif self.play_mode == "physics_unwelded_tennis_rally_neural":
                from tools.anthro.studio import neural_task_controller as ntc

                pol_rel = ntc.PROMOTED_STUDIO_NEURAL_POLICIES["tennis_rally"]
                self._sp_controller = ntc.NeuralTaskController(
                    model,
                    d_ref,
                    task="tennis_rally",
                    policy_path=REPO_ROOT / pol_rel,
                    gravity_g=1.0,
                    total_steps=350,
                )
                feed0 = sp_mod.build_default_tennis_trials()[0].feeds[0]
                self._sp_controller.obs_builder.launch_time_s = float(feed0.launch_time_s)
            else:
                self._sp_controller = sp_mod.UnweldedTennisRallyController(
                    model, self._qp_topology, data_ref=d_ref
                )
            self._sp_start_time = float(data.time)
            self._sp_controller.reset(self.tonic_level, float(data.time))
            self._sp_monitor = safety_mod.SafetyRigMonitor(model, cfg)
            self._sp_monitor.sample_substep(model, data)
            self._sp_launched = False
            self._sp_ctrl_history = []
            self._qp_resync_controller = float(data.time) > 1e-9
        if self._qp_resync_controller:
            self._resync_sports_from_history_or_data(model, data)
            self._qp_resync_controller = False
        return sp_mod, self._sp_controller, self._sp_monitor

    def _resync_sports_from_history_or_data(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        if self._sp_controller is None:
            return
        sim_t = float(data.time)
        dt_ctrl = self._sports_dt_ctrl(model)
        if self._sp_ctrl_history:
            self._sp_ctrl_history = [
                entry for entry in self._sp_ctrl_history if entry[0] <= sim_t + 1e-9
            ]
        if self._sp_ctrl_history:
            grid_t, ctrl_h, _st_b, st_a, lb, la = self._sp_ctrl_history[-1]
            if sim_t < grid_t + dt_ctrl - 1e-9:
                if sim_t <= grid_t + 1e-9 and (not lb):
                    # On-grid scrub at or before ball launch: replay the exact
                    # tee-hold or ball-launch kinematics before reusing ctrl_h.
                    is_soccer = self.play_mode in (
                        "physics_unwelded_soccer_goalie_qp",
                        "physics_unwelded_soccer_goalie_neural",
                    )
                    sp_mod = (
                        _get_fresh_soccer()[0]
                        if is_soccer
                        else _get_fresh_tennis()[0]
                    )
                    if is_soccer:
                        shot0 = sp_mod.build_default_soccer_shots()[0]
                        bjid = int(
                            mujoco.mj_name2id(
                                model, mujoco.mjtObj.mjOBJ_JOINT, "soccer_ball_freejoint"
                            )
                        )
                        start_pos = shot0.start_pos_m
                        launch_vel = shot0.launch_vel_mps
                    else:
                        feed0 = sp_mod.build_default_tennis_trials()[0].feeds[0]
                        bjid = int(
                            mujoco.mj_name2id(
                                model, mujoco.mjtObj.mjOBJ_JOINT, "tennis_ball_freejoint"
                            )
                        )
                        start_pos = feed0.start_pos_m
                        launch_vel = feed0.launch_vel_mps
                    if bjid >= 0:
                        qadr = int(model.jnt_qposadr[bjid])
                        vadr = int(model.jnt_dofadr[bjid])
                        data.qpos[qadr : qadr + 3] = start_pos
                        data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                        if la:
                            data.qvel[vadr : vadr + 3] = launch_vel
                            data.qvel[vadr + 3 : vadr + 6] = 0.0
                            mujoco.mj_forward(model, data)
                        else:
                            data.qvel[vadr : vadr + 6] = 0.0
                self._sp_controller.restore_state(st_a)
                if (
                    self._sp_monitor is not None
                    and isinstance(st_a, dict)
                    and "_monitor_last_step" in st_a
                ):
                    self._sp_monitor.last_step = dict(st_a["_monitor_last_step"])
                self._sp_launched = bool(la)
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t <= grid_t + dt_ctrl + 1e-9:
                self._sp_controller.restore_state(st_a)
                if (
                    self._sp_monitor is not None
                    and isinstance(st_a, dict)
                    and "_monitor_last_step" in st_a
                ):
                    self._sp_monitor.last_step = dict(st_a["_monitor_last_step"])
                self._sp_launched = bool(la)
                self._last_policy_ctrl = None
                self._last_policy_ctrl_time = None
                return

    def _update_sports_telemetry(
        self, info: dict[str, Any], rig_snap: dict[str, Any]
    ) -> None:
        self._sp_phase = str(info.get("phase", "") or "")
        self._sp_tether_tension_n = float(rig_snap.get("tether_tension_n", 0.0) or 0.0)
        self._sp_court_shear_n = float(rig_snap.get("court_shear_n", 0.0) or 0.0)
        self._sp_non_rubber_contacts = int(
            rig_snap.get("non_rubber_floor_contacts", 0) or 0
        )
        r_clr = rig_snap.get("racket_floor_clearance_mm")
        self._sp_racket_clearance_mm = None if r_clr is None else float(r_clr)
        self._sp_racket_released = bool(rig_snap.get("racket_released", False))
        if self.play_mode in (
            "physics_unwelded_soccer_goalie_qp",
            "physics_unwelded_soccer_goalie_neural",
        ):
            self._sp_ball_contacted = bool(info.get("ball_contacted", False))
            self._sp_shot_outcome = (
                "saved_contact" if self._sp_ball_contacted else ("tracking" if info.get("ball_tracking") else "ready")
            )
        else:
            side = str(info.get("stroke_side", "forehand"))
            self._sp_ball_contacted = bool(
                info.get(
                    "ball_contacted",
                    getattr(self._sp_controller, "_stroke_done_for_feed", False),
                )
            )
            self._sp_shot_outcome = (
                f"{side}_struck" if self._sp_ball_contacted else side
            )

    def _compute_sports_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, dt_ctrl: float
    ) -> np.ndarray:
        sp_mod, controller, monitor = self._ensure_sports_qp(model, data)
        t0 = 0.0 if self._sp_start_time is None else float(self._sp_start_time)
        elapsed = max(0.0, float(data.time) - t0)
        ctrl_step = max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        grid_t = t0 + float(ctrl_step) * dt_ctrl

        # Launch canonical soccer shot / tennis feed at exact harness step while
        # holding the ball on the tee beforehand.
        launched_before = bool(self._sp_launched)
        if self.play_mode in (
            "physics_unwelded_soccer_goalie_qp",
            "physics_unwelded_soccer_goalie_neural",
        ):
            shot0 = sp_mod.build_default_soccer_shots()[0]
            launch_step = int(round(float(shot0.launch_time_s) / dt_ctrl))
            bjid = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "soccer_ball_freejoint")
            )
            start_pos = shot0.start_pos_m
            launch_vel = shot0.launch_vel_mps
        else:
            feed0 = sp_mod.build_default_tennis_trials()[0].feeds[0]
            launch_step = int(round(float(feed0.launch_time_s) / dt_ctrl))
            bjid = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tennis_ball_freejoint")
            )
            start_pos = feed0.start_pos_m
            launch_vel = feed0.launch_vel_mps

        if bjid >= 0 and not self._sp_launched:
            qadr = int(model.jnt_qposadr[bjid])
            vadr = int(model.jnt_dofadr[bjid])
            if ctrl_step >= launch_step:
                data.qpos[qadr : qadr + 3] = start_pos
                data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[vadr : vadr + 3] = launch_vel
                data.qvel[vadr + 3 : vadr + 6] = 0.0
                mujoco.mj_forward(model, data)
                self._sp_launched = True
            else:
                data.qpos[qadr : qadr + 3] = start_pos
                data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[vadr : vadr + 6] = 0.0

        state_before = controller.capture_state()
        is_neural = self._is_neural_task_mode(self.play_mode)
        if is_neural and isinstance(state_before, dict):
            state_before["_monitor_last_step"] = dict(monitor.last_step)
        if is_neural:
            ctrl, info = controller.compute_ctrl(
                model, data, monitor=monitor, ctrl_step=ctrl_step, dt_ctrl=dt_ctrl
            )
            if self.play_mode == "physics_unwelded_tennis_rally_neural":
                info["stroke_side"] = "forehand"
        else:
            ctrl, info = controller.compute_ctrl(model, data)
        state_after = controller.capture_state()
        if is_neural and isinstance(state_after, dict):
            state_after["_monitor_last_step"] = dict(monitor.last_step)
        launched_after = bool(self._sp_launched)
        if self._sp_ctrl_history is None:
            self._sp_ctrl_history = []
        self._sp_ctrl_history = [
            entry for entry in self._sp_ctrl_history if entry[0] < grid_t - 1e-9
        ]
        self._sp_ctrl_history.append(
            (float(grid_t), ctrl.copy(), state_before, state_after, launched_before, launched_after)
        )
        if len(self._sp_ctrl_history) > 2500:
            del self._sp_ctrl_history[: len(self._sp_ctrl_history) - 2500]

        rig_snap = (
            dict(monitor.last_step) if is_neural else monitor.sample_substep(model, data)
        )
        self._update_sports_telemetry(info, rig_snap)
        return ctrl

    def _ensure_domestic_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any, Any]:
        qp_mod, qp_gen = _get_fresh_qp()
        safety_mod, _ = _get_fresh_safety_rig()
        if self.play_mode in (
            "physics_unwelded_fruit_juicing_qp",
            "physics_unwelded_fruit_juicing_neural",
        ):
            dom_mod, dom_gen = _get_fresh_fruit_juicing()
        elif self.play_mode in (
            "physics_unwelded_pancake_cooking_qp",
            "physics_unwelded_pancake_cooking_neural",
        ):
            dom_mod, dom_gen = _get_fresh_pancake()
        else:
            dom_mod, dom_gen = _get_fresh_laundry()
        if (
            self._qp_mod_gen != qp_gen
            or self._dom_mod_gen != dom_gen
            or self._dom_mode != self.play_mode
        ):
            self._qp_topology = None
            self._dom_controller = None
            self._dom_monitor = None
            self._qp_mod_gen = qp_gen
            self._dom_mod_gen = dom_gen
            self._dom_mode = self.play_mode
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if (
            self._dom_start_time is not None
            and float(data.time) < float(self._dom_start_time) - 1e-9
        ):
            self._reset_domestic_state()
            self._dom_mode = self.play_mode
        if self._dom_controller is None:
            cfg = (
                self._dom_rig_cfg
                if self._dom_rig_cfg is not None
                else self._build_domestic_rig_config()
            )
            self._dom_rig_cfg = cfg
            d_ref = mujoco.MjData(model)
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_ref, 0)
            mujoco.mj_forward(model, d_ref)
            if self.play_mode == "physics_unwelded_fruit_juicing_qp":
                self._dom_controller = dom_mod.UnweldedFruitJuicingController(
                    model, self._qp_topology, data_ref=d_ref
                )
            elif self.play_mode == "physics_unwelded_fruit_juicing_neural":
                from tools.anthro.studio import neural_task_controller as ntc

                pol_rel = ntc.PROMOTED_STUDIO_NEURAL_POLICIES["fruit_juicing"]
                pol_path = resolve_policy_rel_path(pol_rel, REPO_ROOT)
                if pol_path is None:
                    raise FileNotFoundError(
                        f"Promoted neural fruit juicing policy not found: {pol_rel}"
                    )
                self._dom_controller = ntc.NeuralTaskController(
                    model,
                    d_ref,
                    task="fruit_juicing",
                    policy_path=pol_path,
                )
            elif self.play_mode == "physics_unwelded_pancake_cooking_qp":
                self._dom_controller = dom_mod.UnweldedPancakeCookingController(
                    model, self._qp_topology, data_ref=d_ref, flip_target="plate"
                )
            elif self.play_mode == "physics_unwelded_pancake_cooking_neural":
                from tools.anthro.studio import neural_task_controller as ntc

                pol_rel = ntc.PROMOTED_STUDIO_NEURAL_POLICIES["pancake_cooking"]
                pol_path = resolve_policy_rel_path(pol_rel, REPO_ROOT)
                if pol_path is None:
                    raise FileNotFoundError(
                        f"Promoted neural pancake policy not found: {pol_rel}"
                    )
                self._dom_controller = ntc.NeuralTaskController(
                    model,
                    d_ref,
                    task="pancake_cooking",
                    policy_path=pol_path,
                )
            elif self.play_mode == "physics_unwelded_laundry_handling_neural":
                from tools.anthro.studio import neural_task_controller as ntc

                pol_rel = ntc.PROMOTED_STUDIO_NEURAL_POLICIES["laundry_handling"]
                pol_path = resolve_policy_rel_path(pol_rel, REPO_ROOT)
                if pol_path is None:
                    raise FileNotFoundError(
                        f"Promoted neural laundry policy not found: {pol_rel}"
                    )
                self._dom_controller = ntc.NeuralTaskController(
                    model,
                    d_ref,
                    task="laundry_handling",
                    policy_path=pol_path,
                )
                pbids = tuple(
                    int(model.body(nm).id) for nm in dom_mod.GARMENT_PANEL_BODIES
                )
                gm0 = dom_mod._measure_garment_geometry(
                    model, d_ref, garment_tier="hinged_garment", panel_bids=pbids
                )
                self._dom_init_area = float(gm0["area_m2"])
            else:
                self._dom_controller = dom_mod.UnweldedLaundryHandlingController(
                    model, self._qp_topology, data_ref=d_ref, garment_tier="hinged_garment"
                )
                pbids = tuple(
                    int(model.body(nm).id) for nm in dom_mod.GARMENT_PANEL_BODIES
                )
                gm0 = dom_mod._measure_garment_geometry(
                    model, d_ref, garment_tier="hinged_garment", panel_bids=pbids
                )
                self._dom_init_area = float(gm0["area_m2"])
            self._dom_start_time = float(data.time)
            self._dom_controller.reset(self.tonic_level, float(data.time))
            self._dom_monitor = safety_mod.SafetyRigMonitor(model, cfg)
            self._dom_monitor.sample_substep(model, data)
            self._dom_ctrl_history = []
            self._qp_resync_controller = float(data.time) > 1e-9
        if self._qp_resync_controller:
            self._resync_domestic_from_history_or_data(model, data)
            self._qp_resync_controller = False
        return dom_mod, self._dom_controller, self._dom_monitor

    def _resync_domestic_from_history_or_data(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        if self._dom_controller is None:
            return
        sim_t = float(data.time)
        dt_ctrl = float(model.opt.timestep) * max(1, int(self.policy_frame_skip))
        if self._dom_ctrl_history:
            self._dom_ctrl_history = [
                entry for entry in self._dom_ctrl_history if entry[0] <= sim_t + 1e-9
            ]
        if self._dom_ctrl_history:
            grid_t, ctrl_h, _st_b, st_a = self._dom_ctrl_history[-1]
            if sim_t < grid_t + dt_ctrl - 1e-9:
                self._dom_controller.restore_state(st_a)
                if (
                    self._dom_monitor is not None
                    and isinstance(st_a, dict)
                    and "_monitor_last_step" in st_a
                ):
                    self._dom_monitor.last_step = dict(st_a["_monitor_last_step"])
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t <= grid_t + dt_ctrl + 1e-9:
                self._dom_controller.restore_state(st_a)
                if (
                    self._dom_monitor is not None
                    and isinstance(st_a, dict)
                    and "_monitor_last_step" in st_a
                ):
                    self._dom_monitor.last_step = dict(st_a["_monitor_last_step"])
                self._last_policy_ctrl = None
                self._last_policy_ctrl_time = None
                return

    def _update_domestic_telemetry(
        self,
        dom_mod: Any,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        info: dict[str, Any],
        rig_snap: dict[str, Any],
    ) -> None:
        self._dom_phase = str(info.get("phase", "") or "")
        self._dom_tether_tension_n = float(rig_snap.get("tether_tension_n", 0.0) or 0.0)
        self._dom_non_rubber_contacts = int(
            rig_snap.get("non_rubber_floor_contacts", 0) or 0
        )
        if self.play_mode in (
            "physics_unwelded_fruit_juicing_qp",
            "physics_unwelded_fruit_juicing_neural",
        ):
            lj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dom_mod.JUICER_LEVER_JOINT)
            lev_rad = float(data.qpos[int(model.jnt_qposadr[lj])]) if lj >= 0 else 0.0
            fbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, dom_mod.FRUIT_BODY_NAME)
            fz = float(data.body(fbid).xpos[2]) if fbid >= 0 else 0.0
            self._dom_primary_metric = lev_rad
            self._dom_secondary_metric = fz
            self._dom_hazard_count = 0
            if "active_skill" in info:
                self._dom_status = str(info["active_skill"])
            else:
                st_raw = info.get("stage", 1)
                self._dom_status = (
                    f"stage_{int(st_raw)}"
                    if isinstance(st_raw, (int, float))
                    else str(st_raw)
                )
        elif self.play_mode in (
            "physics_unwelded_pancake_cooking_qp",
            "physics_unwelded_pancake_cooking_neural",
        ):
            pbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, dom_mod.PANCAKE_BODY_NAME)
            pk_cos = float(data.body(pbid).xmat[8]) if pbid >= 0 else 1.0
            pk_z = float(data.body(pbid).xpos[2]) if pbid >= 0 else 0.0
            self._dom_primary_metric = pk_cos
            self._dom_secondary_metric = pk_z
            self._dom_hazard_count = 0
            self._dom_status = "inverted" if pk_cos < -0.90 else "cooking"
        else:
            pbids = tuple(int(model.body(nm).id) for nm in dom_mod.GARMENT_PANEL_BODIES)
            gm = dom_mod._measure_garment_geometry(
                model, data, garment_tier="hinged_garment", panel_bids=pbids
            )
            self._dom_primary_metric = float(gm["area_m2"]) / max(self._dom_init_area, 1e-6)
            self._dom_secondary_metric = float(gm["in_basket_fraction"])
            self._dom_hazard_count = 0
            self._dom_status = "in_basket" if gm["in_basket_fraction"] >= 0.99 else "folding"

    def _compute_domestic_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, dt_ctrl: float
    ) -> np.ndarray:
        dom_mod, controller, monitor = self._ensure_domestic_qp(model, data)
        t0 = 0.0 if self._dom_start_time is None else float(self._dom_start_time)
        elapsed = max(0.0, float(data.time) - t0)
        ctrl_step = max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        grid_t = t0 + float(ctrl_step) * dt_ctrl

        state_before = controller.capture_state()
        is_neural = self._is_neural_task_mode(self.play_mode)
        if is_neural and isinstance(state_before, dict):
            state_before["_monitor_last_step"] = dict(monitor.last_step)
        if is_neural:
            ctrl, info = controller.compute_ctrl(
                model, data, monitor=monitor, ctrl_step=ctrl_step, dt_ctrl=dt_ctrl
            )
        else:
            ctrl, info = controller.compute_ctrl(model, data)
        state_after = controller.capture_state()
        if is_neural and isinstance(state_after, dict):
            state_after["_monitor_last_step"] = dict(monitor.last_step)
        if self._dom_ctrl_history is None:
            self._dom_ctrl_history = []
        self._dom_ctrl_history = [
            entry for entry in self._dom_ctrl_history if entry[0] < grid_t - 1e-9
        ]
        self._dom_ctrl_history.append(
            (float(grid_t), ctrl.copy(), state_before, state_after)
        )
        if len(self._dom_ctrl_history) > 2500:
            del self._dom_ctrl_history[: len(self._dom_ctrl_history) - 2500]

        rig_snap = (
            dict(monitor.last_step) if is_neural else monitor.sample_substep(model, data)
        )
        self._update_domestic_telemetry(dom_mod, model, data, info, rig_snap)
        return ctrl

    def _ensure_assembly_qp(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> tuple[Any, Any, Any]:
        qp_mod, qp_gen = _get_fresh_qp()
        safety_mod, _ = _get_fresh_safety_rig()
        if self.play_mode in (
            "physics_unwelded_modular_assembly_qp",
            "physics_unwelded_modular_assembly_neural",
            "physics_unwelded_modular_assembly_mars_neural",
        ):
            asm_mod, asm_gen = _get_fresh_modular_assembly()
        else:
            asm_mod, asm_gen = _get_fresh_sapling_planting()
        if (
            self._qp_mod_gen != qp_gen
            or self._asm_mod_gen != asm_gen
            or self._asm_mode != self.play_mode
        ):
            self._qp_topology = None
            self._asm_controller = None
            self._asm_monitor = None
            self._qp_mod_gen = qp_gen
            self._asm_mod_gen = asm_gen
            self._asm_mode = self.play_mode
        if self._qp_topology is None:
            self._qp_topology = qp_mod.build_coupling_topology(
                self._ensure_rig_manifest()
            )
        if (
            self._asm_start_time is not None
            and float(data.time) < float(self._asm_start_time) - 1e-9
        ):
            self._reset_assembly_state()
            self._asm_mode = self.play_mode
        if self._asm_controller is None:
            cfg = (
                self._asm_rig_cfg
                if self._asm_rig_cfg is not None
                else self._build_assembly_rig_config()
            )
            self._asm_rig_cfg = cfg
            d_ref = mujoco.MjData(model)
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, d_ref, 0)
            mujoco.mj_forward(model, d_ref)
            phys_cov = (
                self.physical_covering
                if self.physical_covering not in ("", "none")
                else "elastomer_rubber"
            )
            if self.play_mode == "physics_unwelded_modular_assembly_qp":
                self._asm_controller = asm_mod.UnweldedModularAssemblyController(
                    model,
                    self._qp_topology,
                    data_ref=d_ref,
                    covering=phys_cov,
                    gravity_g=float(self.gravity_g),
                    include_pin_stage=True,
                )
                self._asm_controller.reset(self.tonic_level, float(data.time), data=data)
            elif self.play_mode in (
                "physics_unwelded_modular_assembly_neural",
                "physics_unwelded_modular_assembly_mars_neural",
            ):
                from tools.anthro.studio import neural_task_controller as ntc

                pol_key = (
                    "modular_plastic_assembly_mars"
                    if self.play_mode == "physics_unwelded_modular_assembly_mars_neural"
                    else "modular_plastic_assembly"
                )
                pol_rel = ntc.PROMOTED_STUDIO_NEURAL_POLICIES[pol_key]
                pol_path = resolve_policy_rel_path(pol_rel, REPO_ROOT)
                if pol_path is None:
                    raise FileNotFoundError(
                        f"Promoted neural assembly policy not found: {pol_rel}"
                    )
                self._asm_controller = ntc.NeuralTaskController(
                    model,
                    d_ref,
                    task="modular_plastic_assembly",
                    policy_path=pol_path,
                    gravity_g=float(self.gravity_g),
                )
                self._asm_controller.reset(
                    self.tonic_level, float(data.time), model=model, data=d_ref
                )
            elif self.play_mode == "physics_unwelded_sapling_planting_neural":
                from tools.anthro.studio import neural_task_controller as ntc

                pol_rel = ntc.PROMOTED_STUDIO_NEURAL_POLICIES["sapling_planting"]
                pol_path = resolve_policy_rel_path(pol_rel, REPO_ROOT)
                if pol_path is None:
                    raise FileNotFoundError(
                        f"Promoted neural sapling policy not found: {pol_rel}"
                    )
                self._asm_controller = ntc.NeuralTaskController(
                    model,
                    d_ref,
                    task="sapling_planting",
                    policy_path=pol_path,
                    gravity_g=float(self.gravity_g),
                )
                self._asm_controller.reset(
                    self.tonic_level, float(data.time), model=model, data=d_ref
                )
            else:
                self._asm_controller = asm_mod.UnweldedSaplingPlantingController(
                    model,
                    self._qp_topology,
                    data_ref=d_ref,
                    covering=phys_cov,
                    gravity_g=float(self.gravity_g),
                )
                self._asm_controller.reset(self.tonic_level, float(data.time))
            self._asm_start_time = float(data.time)
            self._asm_monitor = safety_mod.SafetyRigMonitor(model, cfg)
            if self.play_mode in (
                "physics_unwelded_modular_assembly_neural",
                "physics_unwelded_modular_assembly_mars_neural",
                "physics_unwelded_sapling_planting_neural",
            ):
                self._asm_monitor.reset()
            else:
                self._asm_monitor.sample_substep(model, data)
            self._asm_ctrl_history = []
            self._qp_resync_controller = float(data.time) > 1e-9
        if self._qp_resync_controller:
            self._resync_assembly_from_history_or_data(model, data)
            self._qp_resync_controller = False
        return asm_mod, self._asm_controller, self._asm_monitor

    def _resync_assembly_from_history_or_data(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        if self._asm_controller is None:
            return
        sim_t = float(data.time)
        dt_ctrl = float(model.opt.timestep) * max(1, int(self.policy_frame_skip))
        if self._asm_ctrl_history:
            self._asm_ctrl_history = [
                entry for entry in self._asm_ctrl_history if entry[0] <= sim_t + 1e-9
            ]
        if self._asm_ctrl_history:
            grid_t, ctrl_h, _st_b, st_a = self._asm_ctrl_history[-1]
            if sim_t < grid_t + dt_ctrl - 1e-9:
                self._asm_controller.restore_state(st_a)
                if (
                    self._asm_monitor is not None
                    and isinstance(st_a, dict)
                    and "_monitor_last_step" in st_a
                ):
                    self._asm_monitor.last_step = dict(st_a["_monitor_last_step"])
                self._last_policy_ctrl = ctrl_h.copy()
                self._last_policy_ctrl_time = float(grid_t)
                self._sync_scrubbed_telemetry(model, data, restore_state=False)
                return
            if sim_t <= grid_t + dt_ctrl + 1e-9:
                self._asm_controller.restore_state(st_a)
                if (
                    self._asm_monitor is not None
                    and isinstance(st_a, dict)
                    and "_monitor_last_step" in st_a
                ):
                    self._asm_monitor.last_step = dict(st_a["_monitor_last_step"])
                self._last_policy_ctrl = None
                self._last_policy_ctrl_time = None
                return

    def _update_assembly_telemetry(
        self,
        asm_mod: Any,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        info: dict[str, Any],
        rig_snap: dict[str, Any],
    ) -> None:
        self._asm_phase = str(info.get("phase", "") or "")
        self._asm_tether_tension_n = float(rig_snap.get("tether_tension_n", 0.0) or 0.0)
        self._asm_non_rubber_contacts = int(
            rig_snap.get("non_rubber_floor_contacts", 0) or 0
        )
        if self.play_mode in (
            "physics_unwelded_modular_assembly_qp",
            "physics_unwelded_modular_assembly_neural",
            "physics_unwelded_modular_assembly_mars_neural",
        ):
            pbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, asm_mod.PANEL_BODY_NAME)
            ssid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, asm_mod.JIG_SLOT_SITE)
            if pbid >= 0 and ssid >= 0:
                ppos = data.body(pbid).xpos
                spos = data.site_xpos[ssid]
                xy_mm = math.hypot(float(ppos[0] - spos[0]), float(ppos[1] - spos[1])) * 1000.0
                up_cos = float(data.body(pbid).xmat[8])
            else:
                xy_mm, up_cos = 0.0, 1.0
            self._asm_primary_metric = xy_mm
            self._asm_secondary_metric = up_cos
            self._asm_status = "seated" if (xy_mm <= 8.0 and up_cos >= 0.97) else str(info.get("stage", "assembly"))
        else:
            sbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, asm_mod.SAPLING_BODY_NAME)
            csid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, asm_mod.PLANTER_CAVITY_SITE)
            if sbid >= 0 and csid >= 0:
                spos = data.body(sbid).xpos
                cpos = data.site_xpos[csid]
                xy_mm = math.hypot(float(spos[0] - cpos[0]), float(spos[1] - cpos[1])) * 1000.0
                up_cos = float(data.body(sbid).xmat[8])
            else:
                xy_mm, up_cos = 0.0, 1.0
            self._asm_primary_metric = xy_mm
            self._asm_secondary_metric = up_cos
            if "active_skill" in info:
                self._asm_status = str(info["active_skill"])
            else:
                self._asm_status = "planted" if (xy_mm <= 36.0 and up_cos >= 0.96) else str(info.get("stage", "planting"))

    def _compute_assembly_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, dt_ctrl: float
    ) -> np.ndarray:
        req_body = (
            "polymer_wall_panel"
            if self.play_mode
            in (
                "physics_unwelded_modular_assembly_qp",
                "physics_unwelded_modular_assembly_neural",
                "physics_unwelded_modular_assembly_mars_neural",
            )
            else "potted_sapling"
        )
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, req_body) < 0:
            self._asm_phase = "scene_missing"
            self._asm_status = "scene_missing"
            return np.full(ANTHRO_NU, float(self.tonic_level), dtype=np.float64)
        asm_mod, controller, monitor = self._ensure_assembly_qp(model, data)
        t0 = 0.0 if self._asm_start_time is None else float(self._asm_start_time)
        elapsed = max(0.0, float(data.time) - t0)
        ctrl_step = max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        grid_t = t0 + float(ctrl_step) * dt_ctrl

        state_before = controller.capture_state()
        is_neural = self._is_neural_task_mode(self.play_mode)
        if is_neural and isinstance(state_before, dict):
            state_before["_monitor_last_step"] = dict(monitor.last_step)
        if is_neural:
            ctrl, info = controller.compute_ctrl(
                model, data, monitor=monitor, ctrl_step=ctrl_step, dt_ctrl=dt_ctrl
            )
        else:
            ctrl, info = controller.compute_ctrl(
                model, data, ctrl_step=ctrl_step, dt_ctrl=dt_ctrl
            )
        state_after = controller.capture_state()
        if is_neural and isinstance(state_after, dict):
            state_after["_monitor_last_step"] = dict(monitor.last_step)
        if self._asm_ctrl_history is None:
            self._asm_ctrl_history = []
        self._asm_ctrl_history = [
            entry for entry in self._asm_ctrl_history if entry[0] < grid_t - 1e-9
        ]
        self._asm_ctrl_history.append(
            (float(grid_t), ctrl.copy(), state_before, state_after)
        )
        if len(self._asm_ctrl_history) > 3000:
            del self._asm_ctrl_history[: len(self._asm_ctrl_history) - 3000]

        rig_snap = (
            dict(monitor.last_step) if is_neural else monitor.sample_substep(model, data)
        )
        self._update_assembly_telemetry(asm_mod, model, data, info, rig_snap)
        return ctrl

    def _compute_bipedal_step_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, dt_ctrl: float
    ) -> np.ndarray:
        _step_mod, controller = self._ensure_bipedal_step_qp(model, data)
        t0 = 0.0 if self._st_start_time is None else float(self._st_start_time)
        elapsed = max(0.0, float(data.time) - t0)
        ctrl_step = max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        grid_t = t0 + float(ctrl_step) * dt_ctrl
        state_before = controller.capture_state()
        ctrl, info = controller.step_at(model, data, ctrl_step, dt_ctrl)
        state_after = controller.capture_state()
        if self._st_ctrl_history is None:
            self._st_ctrl_history = []
        self._st_ctrl_history = [
            entry for entry in self._st_ctrl_history if entry[0] < grid_t - 1e-9
        ]
        self._st_ctrl_history.append(
            (float(grid_t), ctrl.copy(), state_before, state_after)
        )
        if len(self._st_ctrl_history) > 2000:
            del self._st_ctrl_history[: len(self._st_ctrl_history) - 2000]
        self._update_step_telemetry(info)
        return ctrl

    def _sync_scrubbed_telemetry(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        restore_state: bool = True,
    ) -> None:
        if self._is_pick_place_mode(self.play_mode):
            if self._pp_stepper is None or self._pp_mode != self.play_mode:
                return
            t0 = 0.0 if self._pp_start_time is None else float(self._pp_start_time)
            sim_t = float(data.time)
            if sim_t < t0 - 1e-9:
                self._reset_qp_state()
                return
            if restore_state and self._pp_uw_ctrl_history:
                matching = [
                    entry for entry in self._pp_uw_ctrl_history if entry[0] <= sim_t + 1e-9
                ]
                if matching:
                    grid_t, _, state_before, state_after = matching[-1]
                    use_state = state_before if sim_t <= grid_t + 1e-9 else state_after
                    self._restore_pp_state(self._pp_stepper, use_state)
            qp_mod, _ = _get_fresh_qp()
            dt_ctrl = float(model.opt.timestep) * max(
                1, int(self.policy_frame_skip)
            )
            elapsed = max(0.0, sim_t - t0)
            ctrl_step = (
                0
                if elapsed <= 1e-9 or dt_ctrl <= 0.0
                else max(0, int(math.ceil(elapsed / dt_ctrl - 1e-9)) - 1)
            )
            phase_name, _, _, target_wrist = self._pp_stepper.phase_info_at(ctrl_step)
            self._update_pick_place_telemetry(
                qp_mod,
                self._pp_stepper,
                model,
                data,
                phase_name,
                target_wrist,
                record_sample=False,
            )
        elif self._is_bimanual_mode(self.play_mode):
            if self._bm_stepper is None or self._bm_mode != self.play_mode:
                return
            t0 = 0.0 if self._bm_start_time is None else float(self._bm_start_time)
            sim_t = float(data.time)
            if sim_t < t0 - 1e-9:
                self._reset_bimanual_state()
                return
            if restore_state and self._bm_ctrl_history:
                matching = [
                    entry for entry in self._bm_ctrl_history if entry[0] <= sim_t + 1e-9
                ]
                if matching:
                    grid_t, _, state_before, state_after = matching[-1]
                    use_state = state_before if sim_t <= grid_t + 1e-9 else state_after
                    self._restore_bm_state(self._bm_stepper, use_state)
            bm_mod, _ = _get_fresh_bimanual()
            dt_ctrl = float(model.opt.timestep) * max(
                1, int(self.policy_frame_skip)
            )
            elapsed = max(0.0, sim_t - t0)
            ctrl_step = (
                0
                if elapsed <= 1e-9 or dt_ctrl <= 0.0
                else max(0, int(math.ceil(elapsed / dt_ctrl - 1e-9)) - 1)
            )
            phase_name, _, _, target_wrists = self._bm_stepper.phase_info_at(ctrl_step)
            self._update_bimanual_telemetry(
                bm_mod, model, data, phase_name, target_wrists
            )
        elif self._is_chained_mode(self.play_mode):
            if self._ch_stepper is None:
                return
            t0 = 0.0 if self._ch_start_time is None else float(self._ch_start_time)
            sim_t = float(data.time)
            if sim_t < t0 - 1e-9:
                self._reset_chained_state()
                return
            restored_hist = False
            if restore_state and self._ch_ctrl_history:
                matching = [
                    entry for entry in self._ch_ctrl_history if entry[0] <= sim_t + 1e-9
                ]
                if matching:
                    grid_t, _, state_before, state_after = matching[-1]
                    use_state = state_before if sim_t <= grid_t + 1e-9 else state_after
                    self._ch_stepper.restore_state(use_state)
                    restored_hist = True
            if not restored_hist and restore_state:
                dt_ctrl = float(model.opt.timestep) * max(
                    1, int(self.policy_frame_skip)
                )
                elapsed = max(0.0, sim_t - t0)
                ctrl_step = (
                    0
                    if elapsed <= 1e-9 or dt_ctrl <= 0.0
                    else max(0, int(math.ceil(elapsed / dt_ctrl - 1e-9)) - 1)
                )
                self._ch_stepper.resync_from_data(
                    model, data, global_ctrl_step=ctrl_step
                )
            self._update_chained_telemetry(self._ch_stepper.last_workflow_info)
        elif self._is_bipedal_step_mode(self.play_mode):
            if self._st_controller is None:
                return
            t0 = 0.0 if self._st_start_time is None else float(self._st_start_time)
            sim_t = float(data.time)
            if sim_t < t0 - 1e-9:
                self._reset_step_state()
                return
            restored_hist = False
            if restore_state and self._st_ctrl_history:
                matching = [
                    entry for entry in self._st_ctrl_history if entry[0] <= sim_t + 1e-9
                ]
                if matching:
                    grid_t, _, state_before, state_after = matching[-1]
                    use_state = state_before if sim_t <= grid_t + 1e-9 else state_after
                    self._st_controller.restore_state(use_state)
                    restored_hist = True
            if not restored_hist and restore_state:
                dt_ctrl = float(model.opt.timestep) * max(
                    1, int(self.policy_frame_skip)
                )
                elapsed = max(0.0, sim_t - t0)
                ctrl_step = (
                    0
                    if elapsed <= 1e-9 or dt_ctrl <= 0.0
                    else max(0, int(math.ceil(elapsed / dt_ctrl - 1e-9)) - 1)
                )
                self._st_controller.resync_from_data(
                    model, data, global_ctrl_step=ctrl_step
                )
            self._update_step_telemetry(self._st_controller.last_step_info)
        elif self._is_loco_manip_mode(self.play_mode):
            if self._lm_stepper is None:
                return
            t0 = 0.0 if self._lm_start_time is None else float(self._lm_start_time)
            sim_t = float(data.time)
            if sim_t < t0 - 1e-9:
                self._reset_loco_manip_state()
                return
            if restore_state and self._lm_ctrl_history:
                matching = [
                    entry for entry in self._lm_ctrl_history if entry[0] <= sim_t + 1e-9
                ]
                if matching:
                    grid_t, _, state_before, state_after = matching[-1]
                    use_state = state_before if sim_t <= grid_t + 1e-9 else state_after
                    self._lm_stepper.restore_state(use_state)
            self._update_loco_manip_telemetry(self._lm_stepper.last_info)
        elif self._is_sports_mode(self.play_mode):
            if self._sp_controller is None or self._sp_monitor is None:
                return
            t0 = 0.0 if self._sp_start_time is None else float(self._sp_start_time)
            sim_t = float(data.time)
            if sim_t < t0 - 1e-9:
                self._reset_sports_state()
                return
            if restore_state and self._sp_ctrl_history:
                matching = [
                    entry for entry in self._sp_ctrl_history if entry[0] <= sim_t + 1e-9
                ]
                if matching:
                    grid_t, _, st_b, st_a, lb, la = matching[-1]
                    if sim_t <= grid_t + 1e-9:
                        self._sp_controller.restore_state(st_b)
                        self._sp_launched = bool(lb)
                    else:
                        self._sp_controller.restore_state(st_a)
                        self._sp_launched = bool(la)
            rig_snap = self._sp_monitor.sample_substep(model, data)
            self._update_sports_telemetry(self._sp_controller.last_info, rig_snap)
        elif self._is_domestic_mode(self.play_mode):
            if self._dom_controller is None or self._dom_monitor is None:
                return
            t0 = 0.0 if self._dom_start_time is None else float(self._dom_start_time)
            sim_t = float(data.time)
            if sim_t < t0 - 1e-9:
                self._reset_domestic_state()
                return
            if restore_state and self._dom_ctrl_history:
                matching = [
                    entry for entry in self._dom_ctrl_history if entry[0] <= sim_t + 1e-9
                ]
                if matching:
                    grid_t, _, st_b, st_a = matching[-1]
                    use_state = st_b if sim_t <= grid_t + 1e-9 else st_a
                    self._dom_controller.restore_state(use_state)
            if self.play_mode in (
                "physics_unwelded_fruit_juicing_qp",
                "physics_unwelded_fruit_juicing_neural",
            ):
                dom_mod, _ = _get_fresh_fruit_juicing()
            elif self.play_mode in (
                "physics_unwelded_pancake_cooking_qp",
                "physics_unwelded_pancake_cooking_neural",
            ):
                dom_mod, _ = _get_fresh_pancake()
            else:
                dom_mod, _ = _get_fresh_laundry()
            rig_snap = self._dom_monitor.sample_substep(model, data)
            self._update_domestic_telemetry(
                dom_mod, model, data, self._dom_controller.last_info, rig_snap
            )
        elif self._is_assembly_mode(self.play_mode):
            if self._asm_controller is None or self._asm_monitor is None:
                return
            t0 = 0.0 if self._asm_start_time is None else float(self._asm_start_time)
            sim_t = float(data.time)
            if sim_t < t0 - 1e-9:
                self._reset_assembly_state()
                return
            is_neural_asm = self._is_neural_task_mode(self.play_mode)
            if restore_state and self._asm_ctrl_history:
                matching = [
                    entry for entry in self._asm_ctrl_history if entry[0] <= sim_t + 1e-9
                ]
                if matching:
                    grid_t, _, st_b, st_a = matching[-1]
                    use_state = st_b if sim_t <= grid_t + 1e-9 else st_a
                    self._asm_controller.restore_state(use_state)
                    if (
                        is_neural_asm
                        and isinstance(use_state, dict)
                        and "_monitor_last_step" in use_state
                    ):
                        self._asm_monitor.last_step = dict(
                            use_state["_monitor_last_step"]
                        )
            if self.play_mode in (
                "physics_unwelded_modular_assembly_qp",
                "physics_unwelded_modular_assembly_neural",
                "physics_unwelded_modular_assembly_mars_neural",
            ):
                asm_mod, _ = _get_fresh_modular_assembly()
            else:
                asm_mod, _ = _get_fresh_sapling_planting()
            rig_snap = (
                dict(self._asm_monitor.last_step)
                if is_neural_asm
                else self._asm_monitor.sample_substep(model, data)
            )
            self._update_assembly_telemetry(
                asm_mod, model, data, self._asm_controller.last_info, rig_snap
            )
        elif (
            self.play_mode == "physics_workbench_qp"
            and self._qp_target_pos is not None
        ):
            self._qp_wrist_error_mm = (
                float(
                    np.linalg.norm(
                        self._qp_target_pos - data.body("lunate_l").xpos
                    )
                )
                * 1000.0
            )

    def _compute_pick_place_qp_ctrl(
        self, model: mujoco.MjModel, data: mujoco.MjData, dt_ctrl: float
    ) -> np.ndarray:
        qp_mod, stepper = self._ensure_pick_place_qp(model, data)
        t0 = 0.0 if self._pp_start_time is None else float(self._pp_start_time)
        elapsed = max(0.0, float(data.time) - t0)
        ctrl_step = max(0, int(math.floor(elapsed / dt_ctrl + 1e-9)))
        grid_t = t0 + float(ctrl_step) * dt_ctrl
        is_uw = self._is_unwelded_pick_place_mode(self.play_mode)
        state_before = self._capture_pp_state(stepper) if is_uw else None
        ctrl, phase_name, target_wrist = stepper.step_at(
            model, data, ctrl_step, dt_ctrl
        )
        if is_uw and state_before is not None:
            state_after = self._capture_pp_state(stepper)
            if self._pp_uw_ctrl_history is None:
                self._pp_uw_ctrl_history = []
            self._pp_uw_ctrl_history = [
                entry for entry in self._pp_uw_ctrl_history if entry[0] < grid_t - 1e-9
            ]
            self._pp_uw_ctrl_history.append(
                (float(grid_t), ctrl.copy(), state_before, state_after)
            )
            if len(self._pp_uw_ctrl_history) > 2000:
                del self._pp_uw_ctrl_history[: len(self._pp_uw_ctrl_history) - 2000]
        self._update_pick_place_telemetry(
            qp_mod,
            stepper,
            model,
            data,
            phase_name,
            target_wrist,
            record_sample=True,
        )
        return ctrl

    def _apply_kinematic_pose(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        rig = self._ensure_rig_manifest()
        qpos = reference_gait.sample_reference_qpos(
            rig,
            self.clip,
            self.phase,
            hand_posture=self.hand_posture,
        )
        anthro_nq = len(qpos)
        if model.nq < anthro_nq:
            return
        data.qpos[:anthro_nq] = qpos
        if model.nq > anthro_nq and model.nkey > 0:
            data.qpos[anthro_nq:] = model.key_qpos[0, anthro_nq:]
        data.qvel[:] = 0.0
        data.ctrl[:] = 0.0
        data.act[:] = 0.0
        data.sensordata[:] = 0.0
        mujoco.mj_fwdPosition(model, data)
        self._applied_kinematic_key = (self.clip, self.phase, self.hand_posture)
        self._kinematic_dirty = False
        self._snapshot_dirty = True

    def _init_physics_state(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        """Initialize Hill-type muscle activation and control to tonic_level."""
        if (
            self.play_mode
            in (
                "physics_unwelded_soccer_goalie_neural",
                "physics_unwelded_tennis_rally_neural",
                "physics_unwelded_fruit_juicing_neural",
                "physics_unwelded_pancake_cooking_neural",
                "physics_unwelded_laundry_handling_neural",
                "physics_unwelded_modular_assembly_neural",
                "physics_unwelded_modular_assembly_mars_neural",
                "physics_unwelded_sapling_planting_neural",
            )
            and model.nkey > 0
        ):
            mujoco.mj_resetDataKeyframe(model, data, 0)
            self._last_policy_ctrl = None
            self._last_policy_ctrl_time = None
            self._reset_qp_state()
            mujoco.mj_forward(model, data)
            self._snapshot_dirty = True
            return
        data.qvel[:] = 0.0
        data.act[:] = self.tonic_level
        data.ctrl[:] = self.tonic_level
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._reset_qp_state()
        mujoco.mj_forward(model, data)
        self._snapshot_dirty = True

    def _compute_obs_for_policy(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> np.ndarray:
        mujoco.mj_subtreeVel(model, data)
        com_pos = data.body("Full Body").subtree_com
        com_vel = data.subtree_linvel[model.body("Full Body").id]

        r_foot_z = float(data.body("calcn_r").xpos[2])
        l_foot_z = float(data.body("calcn_l").xpos[2])
        r_toes_z = float(data.body("toes_r").xpos[2])
        l_toes_z = float(data.body("toes_l").xpos[2])

        r_touch = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        l_touch = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )
        r_contact = 1.0 if r_touch > export_policy.CONTACT_THRESHOLD_N else 0.0
        l_contact = 1.0 if l_touch > export_policy.CONTACT_THRESHOLD_N else 0.0

        angle = 2.0 * math.pi * self.phase
        com_feats = np.array(
            [float(com_pos[2]), float(com_vel[0]), float(com_vel[1]), float(com_vel[2])],
            dtype=np.float64,
        )
        feet_feats = np.array(
            [r_foot_z, l_foot_z, r_toes_z, l_toes_z, r_contact, l_contact],
            dtype=np.float64,
        )
        phase_feats = np.array([math.sin(angle), math.cos(angle)], dtype=np.float64)

        # Slice Anthro-01 DOFs explicitly so OBS_DIM=1515 stays invariant when
        # dynamic_props=True adds freejoint DOFs to the scene.
        obs = np.concatenate(
            (
                data.qpos[2:ANTHRO_NQ],
                data.qvel[:ANTHRO_NV],
                data.actuator_length[:ANTHRO_NU],
                data.actuator_velocity[:ANTHRO_NU],
                data.act[:ANTHRO_NU],
                com_feats,
                feet_feats,
                phase_feats,
            )
        )
        return np.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-1e6).astype(
            np.float32, copy=False
        )

    def send_if_changes(
        self, snapshot: user_messages.PlaybackStateSnapshot
    ) -> None:
        if snapshot != self._last_snapshot:
            self._last_snapshot = snapshot
            self.handle.send_to_viewer(snapshot)

    def _build_snapshot(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> user_messages.PlaybackStateSnapshot:
        if not self._available_policies:
            self._refresh_available_policies()
        if not self._actuator_names or len(self._actuator_names) != model.nu:
            self._actuator_names = tuple(
                mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), i)
                or f"act_{i}"
                for i in range(model.nu)
            )
        com_z = float(data.body("Full Body").subtree_com[2])
        r_force = float(data.sensor("r_foot").data[0]) + float(
            data.sensor("r_toes").data[0]
        )
        l_force = float(data.sensor("l_foot").data[0]) + float(
            data.sensor("l_toes").data[0]
        )
        peak_act = float(np.max(np.abs(data.act))) if data.act.size else 0.0
        rows = tuple(
            (
                self._actuator_names[i],
                round(float(data.act[i]), 4),
                round(float(data.actuator_length[i]), 4),
            )
            for i in range(model.nu)
        )
        is_pp = self._is_pick_place_mode(self.play_mode)
        is_bm = self._is_bimanual_mode(self.play_mode)
        is_ch = self._is_chained_mode(self.play_mode)
        is_st = self._is_bipedal_step_mode(self.play_mode)
        is_lm = self._is_loco_manip_mode(self.play_mode)
        is_sp = self._is_sports_mode(self.play_mode)
        is_dom = self._is_domestic_mode(self.play_mode)
        is_asm = self._is_assembly_mode(self.play_mode)
        pelvis_up = float(data.body("pelvis").xmat.reshape(3, 3)[2, 1])
        pelvis_tilt_deg = (
            math.degrees(math.acos(min(1.0, max(-1.0, pelvis_up))))
            if math.isfinite(pelvis_up)
            else 0.0
        )
        balance_upright = bool(com_z >= 0.78 and pelvis_tilt_deg <= 15.0)
        balance_bilateral = bool(r_force >= 5.0 and l_force >= 5.0)
        if not balance_bilateral and self._is_balance_mode(self.play_mode):
            bal_mod, _ = _get_fresh_balance()
            r_con, l_con, con_fin = bal_mod.compute_foot_floor_contact_forces(
                model, data
            )
            balance_bilateral = bool(con_fin and r_con >= 20.0 and l_con >= 20.0)
        live_slip = (
            round(float(self._pp_wrist_local_slip_mm), 2)
            if is_pp and self._pp_wrist_local_slip_mm is not None
            else None
        )
        peak_slip = (
            round(float(self._pp_peak_wrist_local_slip_mm), 2)
            if is_pp and self._pp_peak_wrist_local_slip_mm is not None
            else None
        )
        thumb_force = (
            round(float(self._pp_thumb_force_n), 2)
            if is_pp and self._pp_thumb_force_n is not None
            else None
        )
        index_force = (
            round(float(self._pp_index_force_n), 2)
            if is_pp and self._pp_index_force_n is not None
            else None
        )
        shear_ratio = (
            round(float(self._pp_max_shear_ratio), 3)
            if is_pp and self._pp_max_shear_ratio is not None
            else None
        )
        reactive_boost = (
            round(float(self._pp_reactive_squeeze_boost_n), 2)
            if is_pp and self._pp_reactive_squeeze_boost_n is not None
            else None
        )
        bm_r_force = (
            round(float(self._bm_right_force_n), 2)
            if is_bm and self._bm_right_force_n is not None
            else None
        )
        bm_l_force = (
            round(float(self._bm_left_force_n), 2)
            if is_bm and self._bm_left_force_n is not None
            else None
        )
        bm_lift = (
            round(float(self._bm_tote_lift_mm), 2)
            if is_bm and self._bm_tote_lift_mm is not None
            else None
        )
        bm_shift = (
            round(float(self._bm_tote_shift_mm), 2)
            if is_bm and self._bm_tote_shift_mm is not None
            else None
        )
        bm_xc = (
            round(float(self._bm_tactile_xc_mm), 2)
            if is_bm and self._bm_tactile_xc_mm is not None
            else None
        )
        bm_yc = (
            round(float(self._bm_tactile_yc_mm), 2)
            if is_bm and self._bm_tactile_yc_mm is not None
            else None
        )
        bm_dw_r = (
            round(float(self._bm_tactile_dw_r_mm), 2)
            if is_bm and self._bm_tactile_dw_r_mm is not None
            else None
        )
        bm_dw_l = (
            round(float(self._bm_tactile_dw_l_mm), 2)
            if is_bm and self._bm_tactile_dw_l_mm is not None
            else None
        )
        bm_dz_sag = (
            round(float(self._bm_tactile_dz_sag_mm), 2)
            if is_bm and self._bm_tactile_dz_sag_mm is not None
            else None
        )
        bm_dz_diff = (
            round(float(self._bm_tactile_dz_diff_mm), 2)
            if is_bm and self._bm_tactile_dz_diff_mm is not None
            else None
        )
        bm_rtip = (
            round(float(self._bm_right_tip_load_n), 2)
            if is_bm and self._bm_right_tip_load_n is not None
            else None
        )
        bm_ltip = (
            round(float(self._bm_left_tip_load_n), 2)
            if is_bm and self._bm_left_tip_load_n is not None
            else None
        )
        return user_messages.PlaybackStateSnapshot(
            clip=self.clip,
            phase=round(float(self.phase), 4),
            hand_posture=self.hand_posture,
            covering=self.covering,
            include_tote=bool(self.include_tote),
            include_workbench=bool(self.include_workbench),
            include_prop=bool(self.include_prop),
            pelvis_weld_stand=bool(self.pelvis_weld_stand),
            dynamic_props=bool(self.dynamic_props),
            hair_pigment=self.hair_pigment,
            iris_pigment=self.iris_pigment,
            play_mode=self.play_mode,
            selected_policy=self.selected_policy,
            policy_quality=self._resolve_snapshot_policy_quality(),
            available_policies=self._available_policies,
            com_z=round(com_z, 4),
            r_foot_force_n=round(r_force, 2),
            l_foot_force_n=round(l_force, 2),
            peak_act=round(peak_act, 4),
            sim_time=round(float(data.time), 4),
            qp_wrist_error_mm=round(float(self._qp_wrist_error_mm), 2),
            muscle_preview_rows=rows,
            pick_place_phase=(self._pp_phase if is_pp else ""),
            pick_place_grasp_retained=(bool(self._pp_grasp_retained) if is_pp else False),
            active_preset=self._resolve_active_preset(),
            pick_place_wrist_local_slip_mm=live_slip,
            pick_place_peak_wrist_local_slip_mm=peak_slip,
            pick_place_thumb_force_n=thumb_force,
            pick_place_index_force_n=index_force,
            pick_place_max_shear_ratio=shear_ratio,
            pick_place_reactive_squeeze_boost_n=reactive_boost,
            pick_place_reactive_active=(bool(self._pp_reactive_active) if is_pp else False),
            bimanual_phase=(self._bm_phase if is_bm else ""),
            bimanual_grasp_retained=(bool(self._bm_grasp_retained) if is_bm else False),
            bimanual_right_force_n=bm_r_force,
            bimanual_left_force_n=bm_l_force,
            bimanual_tote_lift_mm=bm_lift,
            bimanual_tote_shift_mm=bm_shift,
            pelvis_tilt_deg=round(pelvis_tilt_deg, 2),
            balance_upright=balance_upright,
            balance_bilateral_support=balance_bilateral,
            bimanual_tactile_xc_mm=bm_xc,
            bimanual_tactile_yc_mm=bm_yc,
            bimanual_tactile_dw_r_mm=bm_dw_r,
            bimanual_tactile_dw_l_mm=bm_dw_l,
            bimanual_tactile_dz_sag_mm=bm_dz_sag,
            bimanual_tactile_dz_diff_mm=bm_dz_diff,
            bimanual_right_tip_load_n=bm_rtip,
            bimanual_left_tip_load_n=bm_ltip,
            bimanual_both_seated=(bool(self._bm_both_seated) if is_bm else False),
            chained_stage=(int(self._ch_stage) if is_ch else 0),
            chained_phase=(self._ch_phase if is_ch else ""),
            chained_vial_inside_cavity=(
                bool(self._ch_vial_inside_cavity) if is_ch else False
            ),
            chained_vial_upright_cos=(
                round(float(self._ch_vial_upright_cos), 4)
                if is_ch and self._ch_vial_upright_cos is not None
                else None
            ),
            chained_tote_upright_cos=(
                round(float(self._ch_tote_upright_cos), 4)
                if is_ch and self._ch_tote_upright_cos is not None
                else None
            ),
            chained_tote_airborne=(
                bool(self._ch_tote_airborne) if is_ch else False
            ),
            chained_tote_lift_mm=(
                round(float(self._ch_tote_lift_mm), 2)
                if is_ch and self._ch_tote_lift_mm is not None
                else None
            ),
            chained_tote_shift_mm=(
                round(float(self._ch_tote_shift_mm), 2)
                if is_ch and self._ch_tote_shift_mm is not None
                else None
            ),
            chained_grasp_retained=(
                bool(self._ch_grasp_retained) if is_ch else False
            ),
            chained_thumb_force_n=(
                round(float(self._ch_thumb_force_n), 2)
                if is_ch and self._ch_thumb_force_n is not None
                else None
            ),
            chained_index_force_n=(
                round(float(self._ch_index_force_n), 2)
                if is_ch and self._ch_index_force_n is not None
                else None
            ),
            chained_right_hand_force_n=(
                round(float(self._ch_right_hand_force_n), 2)
                if is_ch and self._ch_right_hand_force_n is not None
                else None
            ),
            chained_left_hand_force_n=(
                round(float(self._ch_left_hand_force_n), 2)
                if is_ch and self._ch_left_hand_force_n is not None
                else None
            ),
            chained_right_tip_load_n=(
                round(float(self._ch_right_tip_load_n), 2)
                if is_ch and self._ch_right_tip_load_n is not None
                else None
            ),
            chained_left_tip_load_n=(
                round(float(self._ch_left_tip_load_n), 2)
                if is_ch and self._ch_left_tip_load_n is not None
                else None
            ),
            step_phase=(self._st_phase if is_st else ""),
            step_index=(int(self._st_step_index) if is_st else 0),
            step_completed_steps=(int(self._st_completed_steps) if is_st else 0),
            step_support_leg=(self._st_support_leg if is_st else ""),
            step_swing_leg=(self._st_swing_leg if is_st else ""),
            step_r_foot_clearance_mm=(
                round(float(self._st_r_clr_mm), 2)
                if is_st and self._st_r_clr_mm is not None
                else None
            ),
            step_l_foot_clearance_mm=(
                round(float(self._st_l_clr_mm), 2)
                if is_st and self._st_l_clr_mm is not None
                else None
            ),
            step_swing_foot_clearance_mm=(
                round(float(self._st_sw_clr_mm), 2)
                if is_st and self._st_sw_clr_mm is not None
                else None
            ),
            step_forward_progress_m=(
                round(float(self._st_fwd_prog_m), 4)
                if is_st and self._st_fwd_prog_m is not None
                else None
            ),
            step_com_forward_progress_m=(
                round(float(self._st_com_fwd_prog_m), 4)
                if is_st and self._st_com_fwd_prog_m is not None
                else None
            ),
            gravity_g=round(float(self.gravity_g), 4),
            physical_covering=str(self.physical_covering),
            pelvis_yaw_deg=round(
                float(self._st_pelvis_yaw_deg) if (is_st or is_lm) else 0.0, 2
            ),
            stance_width_mm=(
                round(float(self._st_stance_width_mm), 2)
                if (is_st or is_lm) and self._st_stance_width_mm is not None
                else None
            ),
            loco_manip_stage=(int(self._lm_stage) if is_lm else 0),
            loco_manip_phase=(self._lm_phase if is_lm else ""),
            loco_manip_grasp_retained=(
                bool(self._lm_grasp_retained) if is_lm else False
            ),
            loco_manip_goal_xy_err_mm=(
                round(float(self._lm_goal_xy_err_mm), 2)
                if is_lm and self._lm_goal_xy_err_mm is not None
                else None
            ),
            sports_scene=str(self.sports_scene),
            sports_phase=(self._sp_phase if is_sp else ""),
            sports_tether_tension_n=(
                round(float(self._sp_tether_tension_n), 3) if is_sp else 0.0
            ),
            sports_court_shear_n=(
                round(float(self._sp_court_shear_n), 3) if is_sp else 0.0
            ),
            sports_non_rubber_contacts=(
                int(self._sp_non_rubber_contacts) if is_sp else 0
            ),
            sports_racket_clearance_mm=(
                round(float(self._sp_racket_clearance_mm), 2)
                if is_sp and self._sp_racket_clearance_mm is not None
                else None
            ),
            sports_racket_released=(bool(self._sp_racket_released) if is_sp else False),
            sports_ball_contacted=(bool(self._sp_ball_contacted) if is_sp else False),
            sports_shot_outcome=(self._sp_shot_outcome if is_sp else ""),
            domestic_scene=str(self.domestic_scene),
            domestic_phase=(self._dom_phase if is_dom else ""),
            domestic_primary_metric=(
                round(float(self._dom_primary_metric), 4) if is_dom else 0.0
            ),
            domestic_secondary_metric=(
                round(float(self._dom_secondary_metric), 4) if is_dom else 0.0
            ),
            domestic_hazard_count=(int(self._dom_hazard_count) if is_dom else 0),
            domestic_tether_tension_n=(
                round(float(self._dom_tether_tension_n), 3) if is_dom else 0.0
            ),
            domestic_non_rubber_contacts=(
                int(self._dom_non_rubber_contacts) if is_dom else 0
            ),
            domestic_status=(self._dom_status if is_dom else ""),
            assembly_scene=str(self.assembly_scene),
            assembly_phase=(self._asm_phase if is_asm else ""),
            assembly_primary_metric=(
                round(float(self._asm_primary_metric), 4) if is_asm else 0.0
            ),
            assembly_secondary_metric=(
                round(float(self._asm_secondary_metric), 4) if is_asm else 0.0
            ),
            assembly_tether_tension_n=(
                round(float(self._asm_tether_tension_n), 3) if is_asm else 0.0
            ),
            assembly_non_rubber_contacts=(
                int(self._asm_non_rubber_contacts) if is_asm else 0
            ),
            assembly_status=(self._asm_status if is_asm else ""),
            sapling_scene_layout=str(self.sapling_scene_layout),
            controller_kind=self._resolve_controller_kind(),
        )

    def _publish_snapshot(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        self._snapshot_dirty = False
        self._last_snapshot_time = float(data.time)
        self.send_if_changes(self._build_snapshot(model, data))

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        spec = self._build_spec()
        self.handle.set_model(spec, watch=self._watched_files())
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self._refresh_available_policies()
        if (
            self.sports_scene in ("soccer_goalie", "tennis_rally")
            and id(event.model) != self._overlay_applied_model_id
        ):
            safety_mod, _ = _get_fresh_safety_rig()
            cfg = (
                self._sp_rig_cfg
                if self._sp_rig_cfg is not None
                else self._build_sports_rig_config()
            )
            self._sp_rig_cfg = cfg
            safety_mod.apply_safety_rig_runtime(event.model, cfg)
            self._overlay_applied_model_id = id(event.model)
        elif (
            self.domestic_scene in ("fruit_juicing", "pancake_cooking", "laundry_handling")
            and id(event.model) != self._overlay_applied_model_id
        ):
            safety_mod, _ = _get_fresh_safety_rig()
            cfg = (
                self._dom_rig_cfg
                if self._dom_rig_cfg is not None
                else self._build_domestic_rig_config()
            )
            self._dom_rig_cfg = cfg
            safety_mod.apply_safety_rig_runtime(event.model, cfg)
            self._overlay_applied_model_id = id(event.model)
        elif (
            self.assembly_scene in ("modular_plastic_assembly", "sapling_planting")
            and id(event.model) != self._overlay_applied_model_id
        ):
            env_cov_mod, _ = _get_fresh_env_covering()
            phys_cov = (
                self.physical_covering
                if self.physical_covering not in ("", "none")
                else "elastomer_rubber"
            )
            env_cov_mod.apply_non_bio_covering_and_gravity(
                event.model,
                covering=phys_cov,
                gravity_g=float(self.gravity_g),
            )
            self._overlay_applied_model_id = id(event.model)
        elif (
            self.physical_covering != "none" or abs(float(self.gravity_g) - 1.0) > 1e-9
        ) and id(event.model) != self._overlay_applied_model_id:
            env_cov_mod, _ = _get_fresh_env_covering()
            env_cov_mod.apply_non_bio_covering_and_gravity(
                event.model,
                covering=self.physical_covering,
                gravity_g=float(self.gravity_g),
            )
            self._overlay_applied_model_id = id(event.model)
        self._actuator_names = tuple(
            mujoco.mj_id2name(event.model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), i)
            or f"act_{i}"
            for i in range(event.model.nu)
        )
        event_path = getattr(event, "path", "")
        same_scene = event_path == self._seen_model_path
        self._seen_model_path = event_path
        if not same_scene:
            self._paused = False
            self._speed_percent = 100.0
        self._single_step_pending = False
        self._history_scrubbed = False
        self._history_ready = False
        self._last_wall_time = None
        self._last_snapshot = None
        self._last_snapshot_time = None
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._reset_qp_state()
        self._snapshot_dirty = True
        self._stepped_this_tick = False

        if self._is_kinematic_mode(self.play_mode):
            self._pending_physics_init = False
            self._apply_kinematic_pose(event.model, event.data)
        elif float(event.data.time) == 0.0:
            self._pending_physics_init = False
            self._apply_kinematic_pose(event.model, event.data)
            self._init_physics_state(event.model, event.data)
        elif self._pending_physics_init:
            self._pending_physics_init = False
            self._init_physics_state(event.model, event.data)
        self._publish_snapshot(event.model, event.data)

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self._qp_topology = None
            self._qp_controller = None
            self._qp_mod_gen = -1
            self._bm_mod_gen = -1
            self._bal_mod_gen = -1
            self._uw_mod_gen = -1
            self._st_mod_gen = -1
            self._lm_mod_gen = -1
            self._sp_mod_gen = -1
            self._dom_mod_gen = -1
            self._asm_mod_gen = -1
            self._reset_qp_state()
            self.handle.reload()

    @messages.handler
    def on_step_control(self, event: messages.StepControlSnapshot) -> bool:
        was_paused = self._paused
        self._paused = event.pause_state != studio_sim.PauseState.UNPAUSED
        self._speed_percent = max(0.0, float(event.speed))
        if not self._paused:
            self._history_scrubbed = False
            if was_paused:
                self._last_wall_time = None
        else:
            self._last_wall_time = None
        return False

    @messages.handler
    def on_pause(self, event: messages.RequestPauseEvent) -> bool:
        was_paused = self._paused
        self._paused = event.pause_state != studio_sim.PauseState.UNPAUSED
        if not self._paused:
            self._history_scrubbed = False
            if was_paused:
                self._last_wall_time = None
        else:
            self._last_wall_time = None
        return False

    @messages.handler
    def on_single_step(self, event: messages.SingleStepEvent) -> bool:
        del event
        self._single_step_pending = True
        self._history_scrubbed = False
        self._snapshot_dirty = True
        if self._is_kinematic_mode(self.play_mode):
            return True
        return False

    @messages.handler
    def on_sim_history_scrub(
        self, event: studio_sim_history.SimHistorySnapshot
    ) -> bool:
        del event
        if not self._history_ready:
            return False
        self._history_scrubbed = True
        self._paused = True
        self._kinematic_dirty = False
        self._last_wall_time = None
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        # Preserve the active QP trajectory across scrub so resuming at a later
        # timestamp continues smoothly without snapping back to q_stand; only
        # resync controller warm-start/integral state on the next step.
        self._qp_resync_controller = True
        self._snapshot_dirty = True
        return False

    @messages.handler
    def on_state_event(self, event: messages.StateEvent) -> bool:
        del event
        self._snapshot_dirty = True
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._qp_resync_controller = True
        return False

    @messages.handler
    def on_set_clip(self, event: user_messages.SetClipEvent) -> None:
        if event.clip in user_messages.CLIP_NAMES:
            self.clip = event.clip
            self.phase = 0.0
            self._last_wall_time = None
            self._history_scrubbed = False
            self._kinematic_dirty = True
            self._snapshot_dirty = True

    @messages.handler
    def on_set_phase(self, event: user_messages.SetPhaseEvent) -> None:
        if math.isfinite(event.phase):
            self.phase = float(event.phase) % 1.0
            self._history_scrubbed = False
            self._kinematic_dirty = True
            self._snapshot_dirty = True

    @messages.handler
    def on_set_hand_posture(
        self, event: user_messages.SetHandPostureEvent
    ) -> None:
        if event.hand_posture in user_messages.HAND_POSTURES:
            self.hand_posture = event.hand_posture
            self._history_scrubbed = False
            self._kinematic_dirty = True
            self._qp_hand_posture_dirty = True
            self._snapshot_dirty = True

    @messages.handler
    def on_set_scene_options(
        self, event: user_messages.SetSceneOptionsEvent
    ) -> None:
        if event.covering not in user_messages.COVERING_MODES:
            return
        new_tote = bool(getattr(event, "include_tote", self.include_tote))
        new_wb = bool(getattr(event, "include_workbench", self.include_workbench))
        new_prop = bool(getattr(event, "include_prop", self.include_prop))
        new_weld = bool(getattr(event, "pelvis_weld_stand", self.pelvis_weld_stand))
        new_dyn = bool(getattr(event, "dynamic_props", self.dynamic_props))
        new_hair = str(getattr(event, "hair_pigment", self.hair_pigment))
        new_iris = str(getattr(event, "iris_pigment", self.iris_pigment))
        ev_grav = getattr(event, "gravity_g", None)
        new_grav = float(self.gravity_g if ev_grav is None else ev_grav)
        ev_pcov = getattr(event, "physical_covering", None)
        new_pcov = str(self.physical_covering if ev_pcov is None else ev_pcov)
        if new_hair not in user_messages.HAIR_PIGMENTS:
            new_hair = self.hair_pigment
        if new_iris not in user_messages.IRIS_PIGMENTS:
            new_iris = self.iris_pigment

        changed = (
            event.covering != self.covering
            or new_tote != self.include_tote
            or new_wb != self.include_workbench
            or new_prop != self.include_prop
            or new_weld != self.pelvis_weld_stand
            or new_dyn != self.dynamic_props
            or new_hair != self.hair_pigment
            or new_iris != self.iris_pigment
            or abs(new_grav - float(self.gravity_g)) > 1e-6
            or new_pcov != self.physical_covering
        )
        if changed:
            self.covering = event.covering
            self.include_tote = new_tote
            self.include_workbench = new_wb
            self.include_prop = new_prop
            self.tote_pos = None
            self.workbench_pos = None
            self.pelvis_weld_stand = new_weld
            self.dynamic_props = new_dyn
            self.hair_pigment = new_hair
            self.iris_pigment = new_iris
            self.gravity_g = new_grav
            self.physical_covering = new_pcov
            self.sports_scene = ""
            self.domestic_scene = ""
            self.assembly_scene = ""
            self.sapling_scene_layout = "v1"
            if (
                self._is_sports_mode(self.play_mode)
                or self._is_domestic_mode(self.play_mode)
                or self._is_assembly_mode(self.play_mode)
            ):
                self.play_mode = "kinematic_play"
                self._reset_qp_state()
                self._last_policy_ctrl = None
                self._last_policy_ctrl_time = None
                self._history_scrubbed = False
                self._kinematic_dirty = True
                self._applied_kinematic_key = None
                self._pending_physics_init = False
            self._overlay_applied_model_id = -1
            self._active_preset = self._resolve_active_preset()
            self.handle.reload()

    @messages.handler
    def on_set_policy(self, event: user_messages.SetPolicyEvent) -> None:
        rel_path = str(getattr(event, "policy_path", ""))
        resolved = resolve_policy_rel_path(rel_path, REPO_ROOT)
        if resolved is None:
            return
        try:
            raw = json.loads(resolved.read_text(encoding="utf-8"))
            export_policy.validate_policy_dict(raw)
            compiled = export_policy.compile_policy_numpy(raw)
        except Exception:
            return
        self.selected_policy = resolved.relative_to(REPO_ROOT).as_posix()
        self.policy_quality = str(raw.get("quality", "smoke_untrained"))
        self._policy_dict = raw
        self._compiled_policy = compiled
        self._loaded_policy_rel = self.selected_policy
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        if (
            self.play_mode == "physics_smoke_untrained"
            and self.selected_policy != DEFAULT_POLICY_REL
        ):
            self.play_mode = "physics_policy"
        self._refresh_available_policies()
        self._snapshot_dirty = True

    @messages.handler
    def on_refresh_policies(self, event: user_messages.RefreshPoliciesEvent) -> None:
        del event
        self._refresh_available_policies()
        self._snapshot_dirty = True

    @messages.handler
    def on_set_play_mode(self, event: user_messages.SetPlayModeEvent) -> None:
        if event.play_mode not in user_messages.PLAY_MODES:
            return
        prev_mode = self.play_mode
        new_mode = event.play_mode
        if (
            self._is_sports_mode(new_mode)
            or self._is_domestic_mode(new_mode)
            or self._is_assembly_mode(new_mode)
        ):
            target_preset = self._PLAY_MODE_TO_PRESET.get(new_mode)
            spec = (
                getattr(user_messages, "WORKBENCH_PRESET_SPECS", {}).get(target_preset)
                if target_preset
                else None
            )
            if spec is not None and target_preset is not None:
                req_sports = str(spec.get("sports_scene", ""))
                req_domestic = str(spec.get("domestic_scene", ""))
                req_assembly = str(spec.get("assembly_scene", ""))
                req_asm_pin = bool(spec.get("assembly_include_pin_stage", True))
                req_sap_layout = str(spec.get("sapling_scene_layout", "v1"))
                req_weld = bool(spec["pelvis_weld_stand"])
                req_grav = float(spec.get("gravity_g", 1.0))
                req_pcov = str(spec.get("physical_covering", "none"))
                if (
                    req_sports != self.sports_scene
                    or req_domestic != self.domestic_scene
                    or req_assembly != self.assembly_scene
                    or req_asm_pin != self.assembly_include_pin_stage
                    or req_sap_layout != self.sapling_scene_layout
                    or req_weld != self.pelvis_weld_stand
                    or abs(req_grav - float(self.gravity_g)) > 1e-6
                    or req_pcov != self.physical_covering
                ):
                    self.on_apply_preset(
                        user_messages.ApplyPresetEvent(preset=target_preset)
                    )
                    return
        self.play_mode = new_mode
        if (
            new_mode == "physics_smoke_untrained"
            and self.selected_policy != DEFAULT_POLICY_REL
        ):
            self.selected_policy = DEFAULT_POLICY_REL
            self._policy_dict = None
            self._compiled_policy = None
            self._loaded_policy_rel = None
            self._sync_policy_quality()
        self._last_wall_time = None
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._reset_qp_state()
        self._active_preset = self._resolve_active_preset()
        self._snapshot_dirty = True

        was_kinematic = self._is_kinematic_mode(prev_mode)
        is_kinematic = self._is_kinematic_mode(new_mode)
        if is_kinematic:
            self._history_scrubbed = False
            self._kinematic_dirty = True
            self._applied_kinematic_key = None
            self._pending_physics_init = False
        elif was_kinematic:
            self._history_scrubbed = False
            handle = getattr(self, "handle", None)
            if (
                handle is not None
                and handle.model is not None
                and handle.data is not None
            ):
                self._pending_physics_init = False
                self._init_physics_state(handle.model, handle.data)
            else:
                self._pending_physics_init = True

    @messages.handler
    def on_reset(self, event: messages.ResetEvent) -> None:
        del event
        self.phase = 0.0
        self._last_wall_time = None
        self._history_scrubbed = False
        self._history_ready = False
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._pending_physics_init = False
        self._reset_qp_state()
        self._snapshot_dirty = True
        if self.handle.model is not None and self.handle.data is not None:
            self._apply_kinematic_pose(self.handle.model, self.handle.data)
            if self._is_physics_mode(self.play_mode):
                self._init_physics_state(self.handle.model, self.handle.data)

    def _restart_sim_state(self, *, unpause: bool = False) -> None:
        handle = getattr(self, "handle", None)
        if unpause:
            self._paused = False
            self._history_scrubbed = False
            if handle is not None and callable(getattr(handle, "dispatch", None)):
                handle.dispatch(
                    messages.RequestPauseEvent(
                        pause_state=studio_sim.PauseState.UNPAUSED
                    )
                )
        if handle is not None and callable(getattr(handle, "dispatch", None)):
            handle.dispatch(messages.ResetEvent())
            return
        self.phase = 0.0
        self._last_wall_time = None
        self._history_scrubbed = False
        self._history_ready = False
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._pending_physics_init = False
        self._reset_qp_state()
        self._snapshot_dirty = True
        if handle is not None and handle.model is not None and handle.data is not None:
            mujoco.mj_resetData(handle.model, handle.data)
            self._apply_kinematic_pose(handle.model, handle.data)
            if self._is_physics_mode(self.play_mode):
                self._init_physics_state(handle.model, handle.data)
            self._publish_snapshot(handle.model, handle.data)

    @messages.handler
    def on_reset_pose(self, event: user_messages.ResetPoseEvent) -> None:
        del event
        self._restart_sim_state(unpause=False)

    @messages.handler
    def on_apply_preset(self, event: user_messages.ApplyPresetEvent) -> None:
        preset_name = str(getattr(event, "preset", ""))
        spec = getattr(user_messages, "WORKBENCH_PRESET_SPECS", {}).get(preset_name)
        if spec is None:
            return
        new_wb = bool(spec["include_workbench"])
        new_tote = bool(spec["include_tote"])
        new_prop = bool(spec["include_prop"])
        new_tote_pos = self._normalize_tote_pos(spec.get("tote_pos"))
        new_wb_pos = self._normalize_tote_pos(spec.get("workbench_pos"))
        new_grav = float(spec.get("gravity_g", 1.0))
        new_pcov = str(spec.get("physical_covering", "none"))
        new_sports = str(spec.get("sports_scene", ""))
        new_domestic = str(spec.get("domestic_scene", ""))
        new_assembly = str(spec.get("assembly_scene", ""))
        new_asm_pin = bool(spec.get("assembly_include_pin_stage", True))
        new_sap_layout = str(spec.get("sapling_scene_layout", "v1"))
        new_cov = str(spec.get("covering", self.covering))
        if new_cov not in user_messages.COVERING_MODES:
            new_cov = self.covering
        new_weld = bool(spec["pelvis_weld_stand"])
        new_dyn = bool(spec["dynamic_props"])
        new_mode = str(spec["play_mode"])
        new_clip = str(spec.get("clip", "stand_neutral"))
        new_hand = str(spec.get("hand_posture", "open"))

        scene_changed = (
            new_wb != self.include_workbench
            or new_tote != self.include_tote
            or new_prop != self.include_prop
            or new_tote_pos != self._normalize_tote_pos(self.tote_pos)
            or new_wb_pos != self._normalize_tote_pos(self.workbench_pos)
            or abs(new_grav - float(self.gravity_g)) > 1e-6
            or new_pcov != self.physical_covering
            or new_sports != self.sports_scene
            or new_domestic != self.domestic_scene
            or new_assembly != self.assembly_scene
            or new_asm_pin != self.assembly_include_pin_stage
            or new_sap_layout != self.sapling_scene_layout
            or new_cov != self.covering
            or new_weld != self.pelvis_weld_stand
            or new_dyn != self.dynamic_props
        )
        self.include_workbench = new_wb
        self.include_tote = new_tote
        self.include_prop = new_prop
        self.tote_pos = new_tote_pos
        self.workbench_pos = new_wb_pos
        self.gravity_g = new_grav
        self.physical_covering = new_pcov
        self.sports_scene = new_sports
        self.domestic_scene = new_domestic
        self.assembly_scene = new_assembly
        self.assembly_include_pin_stage = new_asm_pin
        self.sapling_scene_layout = new_sap_layout
        self.covering = new_cov
        self.pelvis_weld_stand = new_weld
        self.dynamic_props = new_dyn
        self.play_mode = new_mode
        if scene_changed:
            self._overlay_applied_model_id = -1
        if new_clip in user_messages.CLIP_NAMES:
            self.clip = new_clip
        if new_hand in user_messages.HAND_POSTURES:
            self.hand_posture = new_hand
        self.phase = 0.0
        self._active_preset = preset_name
        self._last_wall_time = None
        self._history_scrubbed = False
        self._last_policy_ctrl = None
        self._last_policy_ctrl_time = None
        self._reset_qp_state()
        self._kinematic_dirty = True
        self._applied_kinematic_key = None
        self._snapshot_dirty = True

        handle = getattr(self, "handle", None)
        if scene_changed:
            self._paused = False
            self._pending_physics_init = self._is_physics_mode(new_mode)
            if handle is not None and callable(getattr(handle, "dispatch", None)):
                handle.dispatch(
                    messages.RequestPauseEvent(
                        pause_state=studio_sim.PauseState.UNPAUSED
                    )
                )
            if handle is not None:
                handle.reload()
            return
        self._restart_sim_state(unpause=True)

    @messages.handler
    def on_replay_pick_place(
        self, event: user_messages.ReplayPickPlaceEvent
    ) -> None:
        del event
        target_preset = self._PLAY_MODE_TO_PRESET.get(
            self.play_mode, "pick_place_tabletop"
        )
        self.on_apply_preset(user_messages.ApplyPresetEvent(preset=target_preset))

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        now = time.monotonic()
        self._stepped_this_tick = False
        step_allowed = (not self._paused) or self._single_step_pending

        if self.play_mode == "kinematic_play":
            if self._history_scrubbed and not step_allowed:
                self._last_wall_time = None
                return
            if step_allowed:
                self._history_scrubbed = False
                cycle_s = float(
                    reference_gait.CLIP_METADATA[self.clip]["cycle_seconds"]
                )
                speed_scale = self._speed_percent / 100.0
                if self._single_step_pending and self._paused:
                    dt = (
                        max(
                            float(event.model.opt.timestep)
                            * max(1, int(self.policy_frame_skip)),
                            1.0 / 60.0,
                        )
                        * speed_scale
                    )
                    self._last_wall_time = None
                elif self._last_wall_time is not None:
                    dt = max(0.0, min(0.1, now - self._last_wall_time)) * speed_scale
                    self._last_wall_time = now
                else:
                    dt = 0.0
                    self._last_wall_time = now
                if cycle_s > 0.0 and dt > 0.0:
                    self.phase = (self.phase + dt / cycle_s) % 1.0
                self._apply_kinematic_pose(event.model, event.data)
                self._stepped_this_tick = True
            else:
                self._last_wall_time = None
                if self._kinematic_dirty:
                    self._apply_kinematic_pose(event.model, event.data)
            return

        if self.play_mode == "kinematic_scrub":
            self._last_wall_time = None
            if self._history_scrubbed:
                return
            key = (self.clip, self.phase, self.hand_posture)
            if self._kinematic_dirty or self._applied_kinematic_key != key:
                self._apply_kinematic_pose(event.model, event.data)
            return

        # Physics modes: physics_tonic, physics_smoke_untrained, physics_policy.
        self._last_wall_time = None
        if self._pending_physics_init:
            self._pending_physics_init = False
            self._init_physics_state(event.model, event.data)

        if not step_allowed:
            return

        self._history_scrubbed = False
        self._stepped_this_tick = True

        if self.play_mode == "physics_tonic":
            event.data.ctrl[:] = self.tonic_level
        elif (
            self._is_policy_mode(self.play_mode)
            or self.play_mode == "physics_workbench_qp"
            or self._is_pick_place_mode(self.play_mode)
            or self._is_bimanual_mode(self.play_mode)
            or self._is_balance_mode(self.play_mode)
        ):
            sim_time = float(event.data.time)
            dt_ctrl = (
                self._sports_dt_ctrl(event.model)
                if self._is_sports_mode(self.play_mode)
                else float(event.model.opt.timestep) * max(1, int(self.policy_frame_skip))
            )
            if (
                self._is_bimanual_mode(self.play_mode)
                and self._qp_resync_controller
                and self._bm_stepper is not None
            ):
                self._resync_bimanual_from_history_or_data(event.model, event.data)
                self._qp_resync_controller = False
            elif (
                self._is_unwelded_pick_place_mode(self.play_mode)
                and self._qp_resync_controller
                and self._pp_stepper is not None
            ):
                self._resync_pick_place_from_history_or_data(event.model, event.data)
                self._qp_resync_controller = False
            elif (
                self._is_chained_mode(self.play_mode)
                and self._qp_resync_controller
                and self._ch_stepper is not None
            ):
                self._resync_chained_from_history_or_data(event.model, event.data)
                self._qp_resync_controller = False
            elif (
                self._is_bipedal_step_mode(self.play_mode)
                and self._qp_resync_controller
                and self._st_controller is not None
            ):
                self._resync_step_from_history_or_data(event.model, event.data)
                self._qp_resync_controller = False
            elif (
                self._is_loco_manip_mode(self.play_mode)
                and self._qp_resync_controller
                and self._lm_stepper is not None
            ):
                self._resync_loco_manip_from_history_or_data(event.model, event.data)
                self._qp_resync_controller = False
            elif (
                self._is_sports_mode(self.play_mode)
                and self._qp_resync_controller
                and self._sp_controller is not None
            ):
                self._resync_sports_from_history_or_data(event.model, event.data)
                self._qp_resync_controller = False
            elif (
                self._is_domestic_mode(self.play_mode)
                and self._qp_resync_controller
                and self._dom_controller is not None
            ):
                self._resync_domestic_from_history_or_data(event.model, event.data)
                self._qp_resync_controller = False
            elif (
                self._is_assembly_mode(self.play_mode)
                and self._qp_resync_controller
                and self._asm_controller is not None
            ):
                self._resync_assembly_from_history_or_data(event.model, event.data)
                self._qp_resync_controller = False
            need_ctrl = (
                self._last_policy_ctrl is None
                or self._last_policy_ctrl_time is None
                or sim_time < self._last_policy_ctrl_time - 1e-9
                or (sim_time - self._last_policy_ctrl_time) >= (dt_ctrl - 1e-9)
            )
            if need_ctrl:
                grid_t0: float | None = None
                if self.play_mode == "physics_workbench_qp":
                    ctrl = self._compute_workbench_qp_ctrl(
                        event.model, event.data, dt_ctrl
                    )
                    grid_t0 = self._qp_start_time
                elif self._is_pick_place_mode(self.play_mode):
                    ctrl = self._compute_pick_place_qp_ctrl(
                        event.model, event.data, dt_ctrl
                    )
                    grid_t0 = self._pp_start_time
                elif self._is_bimanual_mode(self.play_mode):
                    ctrl = self._compute_bimanual_tote_qp_ctrl(
                        event.model, event.data, dt_ctrl
                    )
                    grid_t0 = self._bm_start_time
                elif self._is_chained_mode(self.play_mode):
                    ctrl = self._compute_chained_workflow_qp_ctrl(
                        event.model, event.data, dt_ctrl
                    )
                    grid_t0 = self._ch_start_time
                elif self._is_bipedal_step_mode(self.play_mode):
                    ctrl = self._compute_bipedal_step_qp_ctrl(
                        event.model, event.data, dt_ctrl
                    )
                    grid_t0 = self._st_start_time
                elif self._is_loco_manip_mode(self.play_mode):
                    ctrl = self._compute_loco_manip_qp_ctrl(
                        event.model, event.data, dt_ctrl
                    )
                    grid_t0 = self._lm_start_time
                elif self._is_sports_mode(self.play_mode):
                    ctrl = self._compute_sports_qp_ctrl(
                        event.model, event.data, dt_ctrl
                    )
                    grid_t0 = self._sp_start_time
                elif self._is_domestic_mode(self.play_mode):
                    ctrl = self._compute_domestic_qp_ctrl(
                        event.model, event.data, dt_ctrl
                    )
                    grid_t0 = self._dom_start_time
                elif self._is_assembly_mode(self.play_mode):
                    ctrl = self._compute_assembly_qp_ctrl(
                        event.model, event.data, dt_ctrl
                    )
                    grid_t0 = self._asm_start_time
                elif self._is_balance_mode(self.play_mode):
                    ctrl = self._compute_balance_qp_ctrl(event.model, event.data)
                    grid_t0 = self._bal_start_time
                else:
                    obs = self._compute_obs_for_policy(event.model, event.data)
                    ctrl = export_policy.infer_compiled_policy_numpy(
                        self._ensure_compiled_policy(), obs
                    )
                self._last_policy_ctrl = ctrl
                if grid_t0 is not None and dt_ctrl > 0.0:
                    # Re-lock to the exact t0 + k * dt_ctrl control grid after
                    # unaligned SimHistory backward scrub + resume.
                    grid_k = math.floor(
                        max(0.0, sim_time - float(grid_t0)) / dt_ctrl + 1e-9
                    )
                    self._last_policy_ctrl_time = float(grid_t0) + float(grid_k) * dt_ctrl
                else:
                    self._last_policy_ctrl_time = sim_time
            assert self._last_policy_ctrl is not None
            event.data.ctrl[:ANTHRO_NU] = self._last_policy_ctrl[:ANTHRO_NU]

    @messages.handler(priority=messages.Priority.USER)
    def on_step(self, event: messages.StepEvent) -> bool:
        del event
        if self._is_kinematic_mode(self.play_mode):
            if self.kinematic_step_sleep_s > 0.0:
                time.sleep(self.kinematic_step_sleep_s)
            return True
        return False

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        self._history_ready = True
        single_stepped = self._single_step_pending
        self._single_step_pending = False

        if self._is_kinematic_mode(self.play_mode):
            if (
                not self._snapshot_dirty
                and not self._stepped_this_tick
                and not single_stepped
            ):
                return
            self._publish_snapshot(event.model, event.data)
            return

        sim_time = float(event.data.time)
        time_changed = (
            self._last_snapshot_time is None
            or sim_time != self._last_snapshot_time
        )
        if self._stepped_this_tick:
            if (
                self.play_mode
                in (
                    "physics_unwelded_soccer_goalie_neural",
                    "physics_unwelded_tennis_rally_neural",
                )
                and self._sp_monitor is not None
            ):
                self._sp_monitor.sample_substep(event.model, event.data)
            elif (
                self.play_mode
                in (
                    "physics_unwelded_fruit_juicing_neural",
                    "physics_unwelded_pancake_cooking_neural",
                    "physics_unwelded_laundry_handling_neural",
                )
                and self._dom_monitor is not None
            ):
                self._dom_monitor.sample_substep(event.model, event.data)
            elif (
                self.play_mode
                in (
                    "physics_unwelded_modular_assembly_neural",
                    "physics_unwelded_modular_assembly_mars_neural",
                    "physics_unwelded_sapling_planting_neural",
                )
                and self._asm_monitor is not None
            ):
                self._asm_monitor.sample_substep(event.model, event.data)
        if not self._snapshot_dirty and not time_changed:
            return
        if not self._stepped_this_tick:
            self._sync_scrubbed_telemetry(event.model, event.data)
        self._publish_snapshot(event.model, event.data)
