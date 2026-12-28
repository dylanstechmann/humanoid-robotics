#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Reproducible, fail-closed promotion gate CLI for Anthro-01 neural policies (M25).

Verifies every required gate locally on float64 CPU before writing a single
byte into ``robots/anthro-01/policies/{,assembly,domestic,sports}/``:
1. Schema validation, pure ASCII, zero host-specific paths, and simulation-only flags.
2. Float32 16-step sequential (recurrent) or 3-case (MLP) stdlib-vs-NumPy parity ``< 1e-5``.
3. 100% independent local float64 CPU canonical trial pass.
4. Held-out unseen perturbation robustness ``>= --min-heldout`` (default ``9/12``,
   ``seed = 9001``). Registered off-world assembly slots additionally require
   ``>= 8/12`` on ``seed = 7777``; both runs are mandatory. Use ``--dry-run``
   to evaluate without writing.

Exits non-zero with ZERO destination files written if any gate fails.
Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import export_policy as ep, heldout_eval as he, recurrent_actor as ra  # noqa: E402
from tools.anthro.offworld_manip_sweep import OFFWORLD_SLOTS  # noqa: E402

PROMOTION_REPORT_SCHEMA = "humanoid-robotics/anthro-policy-promotion/1"
ASSEMBLY_TASKS = frozenset(cfg["task"] for cfg in OFFWORLD_SLOTS.values())
OFFWORLD_SECONDARY_SEED = 7777
OFFWORLD_SECONDARY_MIN_PASS = 8

FORBIDDEN_PATH_RE = re.compile(
    "|".join(
        (
            "/work" + "space/",
            "/ho" + "me/",
            "/Us" + "ers/",
            r"[A-Za-z]:\\",
        )
    )
)

FAMILY_DEST_DIR: dict[str, Path] = {
    "assembly": REPO_ROOT / "robots" / "anthro-01" / "policies" / "assembly",
    "domestic": REPO_ROOT / "robots" / "anthro-01" / "policies" / "domestic",
    "sports": REPO_ROOT / "robots" / "anthro-01" / "policies" / "sports",
    "locomotion": REPO_ROOT / "robots" / "anthro-01" / "policies",
}


def validate_policy_hygiene_stdlib(raw_text: str, pol: dict[str, Any]) -> list[str]:
    """Pure-stdlib static validation of ASCII, host-path, safety flags, and schema."""
    failures: list[str] = []
    if not raw_text.isascii():
        failures.append("non_ascii_content")
    if FORBIDDEN_PATH_RE.search(raw_text) is not None:
        failures.append("host_path_leak")
    if pol.get("simulation_only") is not True:
        failures.append("simulation_only_not_true")
    for flag in (
        "physical_operation_authorized",
        "manufacturing_release",
        "protective_functions_qualified",
    ):
        if pol.get(flag) is not False:
            failures.append(f"{flag}_not_false")
    for opt_false in ("wood_used", "bioprinted_skin_used"):
        if opt_false in pol and pol.get(opt_false) is not False:
            failures.append(f"{opt_false}_not_false")
    try:
        if ra.is_recurrent_policy(pol):
            ra.validate_recurrent_policy_dict(pol)
        elif pol.get("schema") == ep.POLICY_SCHEMA:
            ep.validate_policy_dict(pol)
        else:
            # Domestic / assembly / sports stateless schemas
            if int(pol.get("action_dim", -1)) != ep.ACTION_DIM:
                raise ValueError("Invalid action_dim")
    except Exception as exc:
        failures.append(f"schema_invalid:{exc}")
    return failures


def run_promotion_gate(
    *,
    policy_path: Path,
    task: str,
    family: str,
    dest_name: str | None = None,
    dest_dir: Path | None = None,
    quality_label: str | None = None,
    min_heldout: int = he.HELDOUT_MIN_PASS_DEFAULT,
    heldout_trials: int = he.HELDOUT_TRIALS_DEFAULT,
    heldout_seed: int = he.HELDOUT_SEED_DEFAULT,
    gravity_g: float = 1.0,
    covering: str | None = None,
    workers: int = 4,
    parity_seed: int = 25,
    dry_run: bool = False,
    skip_physics_for_hygiene_test: bool = False,
) -> dict[str, Any]:
    """Evaluate all promotion gates fail-closed and write destination files only on full pass."""
    if family not in FAMILY_DEST_DIR:
        raise ValueError(f"Unsupported family {family!r}; expected {tuple(FAMILY_DEST_DIR)}")

    failures: list[str] = []
    raw_text = policy_path.read_text(encoding="utf-8")
    pol = json.loads(raw_text)
    failures.extend(validate_policy_hygiene_stdlib(raw_text, pol))

    g = float(gravity_g)
    resolved_cov = (
        str(covering)
        if covering is not None
        else he.default_assembly_covering_for_gravity(g)
        if family == "assembly"
        else "elastomer_rubber"
    )
    if not math.isfinite(g) or g <= 0.0:
        raise ValueError("gravity_g must be finite and positive")
    offworld_assembly = family == "assembly" and abs(g - 1.0) > 1e-6
    offworld_slot: str | None = None
    filename = dest_name or f"trained_{task}_gru_colab.json"
    if (family == "assembly") != (task in ASSEMBLY_TASKS):
        failures.append("assembly_task_family_mismatch")
    if family == "assembly":
        metadata = pol.get("training_metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        trained_g = metadata.get("gravity_g")
        if (offworld_assembly or trained_g is not None) and (
            type(trained_g) not in (int, float)
            or not math.isclose(trained_g, g, abs_tol=1e-6, rel_tol=0.0)
        ):
            failures.append("assembly_policy_gravity_mismatch")

        if offworld_assembly:
            offworld_slot = next(
                (
                    name
                    for name, cfg in OFFWORLD_SLOTS.items()
                    if cfg["task"] == task
                    and abs(cfg["gravity_g"] - g) <= 1e-6
                    and cfg["covering"] == resolved_cov
                ),
                None,
            )
            if offworld_slot is None:
                failures.append("unregistered_offworld_assembly_slot")
            else:
                registered_filename = f"trained_{offworld_slot}_gru_colab.json"
                if dest_name is not None and dest_name != registered_filename:
                    failures.append(f"offworld_destination_must_be:{registered_filename}")
                filename = registered_filename
                layout = OFFWORLD_SLOTS[offworld_slot]["scene_layout"]
                if layout is not None and metadata.get("sapling_scene_layout") != layout:
                    failures.append(f"offworld_policy_scene_layout_must_be:{layout}")
            if metadata.get("covering") != resolved_cov:
                failures.append("offworld_policy_covering_mismatch")
            if (
                heldout_seed != he.HELDOUT_SEED_DEFAULT
                or heldout_trials != he.HELDOUT_TRIALS_DEFAULT
                or not he.HELDOUT_MIN_PASS_DEFAULT <= min_heldout <= heldout_trials
            ):
                failures.append("offworld_requires_seed_9001_and_at_least_9_of_12")
        elif any(filename == f"trained_{slot}_gru_colab.json" for slot in OFFWORLD_SLOTS):
            failures.append("offworld_destination_requires_offworld_slot")

    if quality_label:
        if ra.is_recurrent_policy(pol):
            pol["policy_quality"] = str(quality_label)
        else:
            pol["quality"] = str(quality_label)

    pol_task = str(pol.get("task", ""))
    allowed_tasks = {str(task)}
    if str(task) == "bipedal_step":
        allowed_tasks.add("track_reference_gait")
    if (pol_task or offworld_assembly) and pol_task not in allowed_tasks:
        failures.append(f"task_mismatch:{pol_task}!={task}")

    parity_fixture: dict[str, Any] | None = None
    parity_max_err: float | None = None
    canonical_eval: dict[str, Any] | None = None
    heldout_eval: dict[str, Any] | None = None
    secondary_heldout_eval: dict[str, Any] | None = None

    if not failures and not skip_physics_for_hygiene_test:
        # Gate 2: Float32 stdlib-vs-NumPy parity (< 1e-5)
        if ra.is_recurrent_policy(pol):
            parity_fixture = ra.verify_recurrent_policy_parity(
                pol, seq_steps=16, seed=int(parity_seed)
            )
            replay_err = ra.verify_recurrent_parity_fixture_stdlib(pol, parity_fixture)
            parity_max_err = max(
                float(parity_fixture["max_abs_diff_stdlib_vs_numpy"]), float(replay_err)
            )
            if not (bool(parity_fixture["passed"]) and parity_max_err < 1e-5):
                failures.append(f"parity_failed:{parity_max_err:.3e}")
        else:
            if family == "assembly":
                from rl.assembly_env import verify_assembly_policy_parity

                parity_fixture = verify_assembly_policy_parity(pol)
            elif family == "domestic":
                from rl.domestic_env import verify_domestic_policy_parity

                parity_fixture = verify_domestic_policy_parity(pol)
            elif family == "sports":
                from rl.sports_env import verify_sports_policy_parity

                parity_fixture = verify_sports_policy_parity(pol)
            else:
                parity_fixture = ep.build_parity_fixture(
                    pol,
                    policy_filename=dest_name or policy_path.name,
                    seed=int(parity_seed),
                )
            parity_max_err = float(
                parity_fixture.get(
                    "max_abs_diff_stdlib_vs_numpy",
                    parity_fixture.get("max_abs_diff", 1.0),
                )
            )
            if not (parity_max_err < 1e-5):
                failures.append(f"parity_failed:{parity_max_err:.3e}")

        # Gate 3: Independent local float64 CPU canonical evaluation (100% pass)
        if family == "assembly":
            from rl.distill_assembly_policy import evaluate_assembly_policy

            canonical_eval = evaluate_assembly_policy(
                pol, task=task, gravity_g=g, covering=resolved_cov
            )
            if not canonical_eval.get("passed", False) or (
                offworld_assembly
                and (canonical_eval.get("passed_count"), canonical_eval.get("total_trials")) != (3, 3)
            ):
                failures.append(
                    f"canonical_failed:{canonical_eval.get('passed_count')}/{canonical_eval.get('total_trials')}"
                )
        elif family == "domestic":
            from rl.distill_domestic_policy import evaluate_domestic_policy_float64

            canonical_eval = evaluate_domestic_policy_float64(pol, task=task)
            if not bool(canonical_eval.get("passed", False)):
                failures.append(
                    f"canonical_failed:{canonical_eval.get('passed_count')}/{canonical_eval.get('total_trials')}"
                )
        elif family == "sports":
            from rl.distill_sports_policy import (
                evaluate_neural_soccer_goalie,
                evaluate_neural_tennis_rally,
            )

            if task == "soccer_goalie":
                canonical_eval = evaluate_neural_soccer_goalie(pol)
            else:
                canonical_eval = evaluate_neural_tennis_rally(pol)
            if not bool(canonical_eval.get("all_canonical_passed", False)):
                failures.append("canonical_sports_failed")
        else:
            from rl.distill_qp_policy import _evaluate_student_closed_loop

            canonical_eval = _evaluate_student_closed_loop(
                pol,
                task=task,
                physics_xml=ep.DEFAULT_PHYSICS_XML_PATH,
                eval_episodes=3,
                eval_steps=720 if task == "bipedal_step" else 500,
                frame_skip=5,
                seed=int(parity_seed),
                gait_period_s=7.2,
                gravities=(g,),
            )
            if not (
                bool(canonical_eval.get("all_finite", False))
                and int(canonical_eval.get("collapsed_episodes", 1)) == 0
            ):
                failures.append(
                    f"canonical_collapsed:{canonical_eval.get('collapsed_episodes')}/{canonical_eval.get('eval_episodes')}"
                )

        # Gate 4: Unseen held-out perturbation robustness (>= min_heldout / heldout_trials)
        if int(heldout_trials) > 0 and task in he.SUPPORTED_HELDOUT_TASKS:
            if task == "bipedal_step" and abs(g - 1.0) > 1e-6:
                heldout_eval = he.evaluate_multigravity_bipedal_heldout(
                    pol,
                    seed=int(heldout_seed),
                    gravities=(g,),
                    trials_per_gravity=int(heldout_trials),
                    workers=int(workers),
                )
            else:
                heldout_eval = he.evaluate_heldout(
                    pol,
                    task,
                    seed=int(heldout_seed),
                    num_trials=int(heldout_trials),
                    gravity_g=g,
                    covering=resolved_cov if family == "assembly" else None,
                    workers=int(workers),
                )
            if int(heldout_eval["passed_count"]) < int(min_heldout):
                failures.append(
                    f"heldout_below_gate:{heldout_eval['passed_count']}/{heldout_eval['total_trials']}<{min_heldout}"
                )
            if offworld_assembly:
                if (heldout_eval.get("seed"), heldout_eval.get("total_trials")) != (
                    he.HELDOUT_SEED_DEFAULT, he.HELDOUT_TRIALS_DEFAULT
                ):
                    failures.append("offworld_primary_heldout_incomplete")
                secondary_heldout_eval = he.evaluate_heldout(
                    pol,
                    task,
                    seed=OFFWORLD_SECONDARY_SEED,
                    num_trials=he.HELDOUT_TRIALS_DEFAULT,
                    gravity_g=g,
                    covering=resolved_cov,
                    workers=int(workers),
                )
                if (secondary_heldout_eval.get("seed"), secondary_heldout_eval.get("total_trials")) != (
                    OFFWORLD_SECONDARY_SEED, he.HELDOUT_TRIALS_DEFAULT
                ):
                    failures.append("offworld_secondary_heldout_incomplete")
                if int(secondary_heldout_eval["passed_count"]) < OFFWORLD_SECONDARY_MIN_PASS:
                    failures.append(
                        f"secondary_heldout_below_gate:{secondary_heldout_eval['passed_count']}"
                        f"/{secondary_heldout_eval['total_trials']}<{OFFWORLD_SECONDARY_MIN_PASS}"
                    )

    promoted = bool(len(failures) == 0 and not skip_physics_for_hygiene_test)
    written_files: list[str] = []

    if promoted and not dry_run:
        target_dir = dest_dir if dest_dir is not None else FAMILY_DEST_DIR[family]
        dst_pol = target_dir / filename
        dst_fix = dst_pol.with_name(f"{dst_pol.stem}_parity_fixture.json")
        target_dir.mkdir(parents=True, exist_ok=True)
        ep.write_json_ascii(dst_pol, pol)
        assert parity_fixture is not None
        ep.write_json_ascii(dst_fix, parity_fixture)
        # Re-check written ASCII & host paths fail-closed.
        for p in (dst_pol, dst_fix):
            txt = p.read_text(encoding="utf-8")
            if (not txt.isascii()) or (FORBIDDEN_PATH_RE.search(txt) is not None):
                dst_pol.unlink(missing_ok=True)
                dst_fix.unlink(missing_ok=True)
                raise RuntimeError(f"Post-write hygiene check failed for {p.name}")
        written_files = [dst_pol.name, dst_fix.name]

    return {
        "schema": PROMOTION_REPORT_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "task": str(task),
        "family": str(family),
        "gravity_g": round(g, 4),
        "covering": resolved_cov,
        "offworld_slot": offworld_slot,
        "destination_name": filename,
        "promoted": bool(promoted and not dry_run),
        "all_gates_passed": bool(promoted),
        "dry_run": bool(dry_run),
        "failures": failures,
        "parity_max_err": parity_max_err,
        "canonical_eval": canonical_eval,
        "heldout_eval": heldout_eval,
        "secondary_heldout_eval": secondary_heldout_eval,
        "min_heldout_required": int(min_heldout),
        "secondary_min_heldout_required": OFFWORLD_SECONDARY_MIN_PASS if offworld_assembly else None,
        "written_files": written_files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed local float64 promotion gate for Anthro-01 neural policies."
    )
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--family", choices=tuple(FAMILY_DEST_DIR), required=True)
    parser.add_argument("--dest-name", type=str, default=None)
    parser.add_argument("--dest-dir", type=Path, default=None)
    parser.add_argument("--quality-label", type=str, default=None)
    parser.add_argument("--min-heldout", type=int, default=he.HELDOUT_MIN_PASS_DEFAULT)
    parser.add_argument("--heldout-trials", type=int, default=he.HELDOUT_TRIALS_DEFAULT)
    parser.add_argument("--heldout-seed", type=int, default=he.HELDOUT_SEED_DEFAULT)
    parser.add_argument("--gravity-g", type=float, default=1.0)
    parser.add_argument("--covering", type=str, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rep = run_promotion_gate(
        policy_path=args.policy,
        task=args.task,
        family=args.family,
        dest_name=args.dest_name,
        dest_dir=args.dest_dir,
        quality_label=args.quality_label,
        min_heldout=int(args.min_heldout),
        heldout_trials=int(args.heldout_trials),
        heldout_seed=int(args.heldout_seed),
        gravity_g=float(args.gravity_g),
        covering=args.covering,
        workers=int(args.workers),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
