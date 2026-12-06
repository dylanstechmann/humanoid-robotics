"""Sequential runner executing all four Anthro-01 MuJoCo benchmark harnesses."""

from __future__ import annotations

import json
import sys
from typing import Any

from benchmarks.common import (
    DEFAULT_ARCHETYPE,
    DEFAULT_COVERING,
    DEFAULT_GRAVITY_G,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    FRAME_SKIP,
    SUITE_SCHEMA,
    build_benchmark_arg_parser,
    compute_physics_xml_sha256,
    validate_benchmark_params,
    write_json_ascii,
)
from benchmarks.dexterous_manipulation import run_benchmark as run_dexterous
from benchmarks.locomotion_benchmark import run_benchmark as run_locomotion
from benchmarks.thermal_wear_stress import run_benchmark as run_thermal
from benchmarks.vascular_skin_flex import run_benchmark as run_vascular


def run_all_benchmarks(
    *,
    seed: int = DEFAULT_SEED,
    covering: str = DEFAULT_COVERING,
    archetype: str = DEFAULT_ARCHETYPE,
    gravity_g: float = DEFAULT_GRAVITY_G,
    steps: int = DEFAULT_STEPS,
) -> dict[str, Any]:
    """Execute all four Anthro-01 benchmark harnesses sequentially and deterministically."""
    seed, covering, archetype, gravity_g, steps = validate_benchmark_params(
        seed=seed,
        covering=covering,
        archetype=archetype,
        gravity_g=gravity_g,
        steps=steps,
    )

    import mujoco  # lazy optional import

    results: dict[str, dict[str, Any]] = {}
    for runner in (run_locomotion, run_dexterous, run_thermal, run_vascular):
        res = runner(
            seed=seed,
            covering=covering,
            archetype=archetype,
            gravity_g=gravity_g,
            steps=steps,
        )
        results[res["benchmark_id"]] = res

    all_passed = all(bool(item["passed"]) for item in results.values())
    return {
        "schema": SUITE_SCHEMA,
        "seed": int(seed),
        "covering": str(covering),
        "archetype": str(archetype),
        "gravity_g": float(gravity_g),
        "steps": int(steps),
        "frame_skip": FRAME_SKIP,
        "physics_xml_sha256": compute_physics_xml_sha256(),
        "mujoco_version": str(mujoco.__version__),
        "simulation_only": True,
        "physical_operation_authorized": False,
        "passed": bool(all_passed),
        "benchmark_count": len(results),
        "benchmarks": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_benchmark_arg_parser(
        "Run all four Anthro-01 MuJoCo benchmark harnesses sequentially."
    )
    args = parser.parse_args(argv)
    try:
        suite = run_all_benchmarks(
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
        write_json_ascii(args.out, suite)
    print(json.dumps(suite, indent=2, sort_keys=True, ensure_ascii=True))
    return 0 if suite["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
