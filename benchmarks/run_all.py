"""Sequential runner executing all four Anthro-01 MuJoCo benchmark harnesses.

Supports single-configuration suites, multi-covering / multi-archetype matrix
sweeps (``--coverings``, ``--archetypes``), and fail-closed
``settlement-sim/contribution/1`` bundle export (``--export-contribution``)
self-validated via ``humanoid_robotics.settlement_intake``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from benchmarks.common import (
    DEFAULT_ARCHETYPE,
    DEFAULT_COVERING,
    DEFAULT_GRAVITY_G,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    FRAME_SKIP,
    MATRIX_SCHEMA,
    REPO_ROOT,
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
from humanoid_robotics.anthro_specs import EXPECTED_ARCHETYPES, EXPECTED_COVERINGS
from humanoid_robotics.settlement_intake import (
    ALLOWED_AUTHOR_MODES,
    ALLOWED_DIRECTIONS,
    CONTRIBUTION_SCHEMA,
    GIT_SHA40_RE,
    RAW_SAVE_TOP_KEYS,
    ZERO_SHA40,
    validate_contribution_doc,
)
from humanoid_robotics.strict_json import loads_strict
from humanoid_robotics.task import TaskContractError


def parse_selection_list(
    raw: str,
    allowed: tuple[str, ...],
    field: str,
) -> tuple[str, ...]:
    """Parse a comma-separated list or ``'all'`` against ``allowed`` fail-closed."""
    if not isinstance(raw, str):
        raise ValueError(f"{field} must be a string")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"{field} must not be empty")
    if cleaned.lower() == "all":
        return tuple(allowed)

    selected: list[str] = []
    seen: set[str] = set()
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"{field} contains an empty entry: {raw!r}")
        if token not in allowed:
            raise ValueError(
                f"Unknown {field} entry {token!r}; expected one of {list(allowed)!r} or 'all'"
            )
        if token not in seen:
            seen.add(token)
            selected.append(token)
    if not selected:
        raise ValueError(f"{field} resolved to an empty list")
    return tuple(selected)


def _validate_git_sha40(sha: str | None, field: str) -> str:
    if not isinstance(sha, str) or not GIT_SHA40_RE.fullmatch(sha) or sha == ZERO_SHA40:
        raise ValueError(f"{field} must be a valid non-zero 40-char lowercase hex git SHA")
    return sha


def resolve_git_head_sha(repo_dir: Path, field: str) -> str:
    """Resolve a non-zero 40-hex git HEAD SHA strictly from repo root ``repo_dir``."""
    target = Path(repo_dir)
    if not target.is_dir():
        raise ValueError(f"Cannot resolve {field}: git repository directory not found")
    target_resolved = target.resolve()
    try:
        top_proc = subprocess.run(
            ["git", "-C", str(target_resolved), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Cannot verify {field} git repository root: {exc}") from exc
    if top_proc.returncode != 0:
        raise ValueError(
            f"Cannot resolve {field}: git rev-parse --show-toplevel exited {top_proc.returncode}"
        )
    toplevel = Path(top_proc.stdout.strip()).resolve()
    if toplevel != target_resolved:
        raise ValueError(
            f"Cannot resolve {field}: target directory is not a standalone git repository root"
        )
    try:
        proc = subprocess.run(
            ["git", "-C", str(target_resolved), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Cannot resolve {field} via git rev-parse HEAD: {exc}") from exc
    if proc.returncode != 0:
        raise ValueError(f"Cannot resolve {field}: git rev-parse HEAD exited {proc.returncode}")
    return _validate_git_sha40(proc.stdout.strip(), field)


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


def run_benchmark_matrix(
    *,
    seed: int = DEFAULT_SEED,
    coverings: tuple[str, ...] = (DEFAULT_COVERING,),
    archetypes: tuple[str, ...] = (DEFAULT_ARCHETYPE,),
    gravity_g: float = DEFAULT_GRAVITY_G,
    steps: int = DEFAULT_STEPS,
) -> dict[str, Any]:
    """Run all 4 benchmarks across every ``(covering, archetype)`` pair deterministically."""
    if not coverings:
        raise ValueError("coverings must be non-empty")
    if not archetypes:
        raise ValueError("archetypes must be non-empty")

    norm_coverings: list[str] = []
    for cov in coverings:
        _, valid_cov, _, _, _ = validate_benchmark_params(
            seed=seed,
            covering=cov,
            archetype=DEFAULT_ARCHETYPE,
            gravity_g=gravity_g,
            steps=steps,
        )
        if valid_cov not in norm_coverings:
            norm_coverings.append(valid_cov)

    norm_archetypes: list[str] = []
    for arch in archetypes:
        seed, _, valid_arch, gravity_g, steps = validate_benchmark_params(
            seed=seed,
            covering=DEFAULT_COVERING,
            archetype=arch,
            gravity_g=gravity_g,
            steps=steps,
        )
        if valid_arch not in norm_archetypes:
            norm_archetypes.append(valid_arch)

    suites: list[dict[str, Any]] = []
    for cov in norm_coverings:
        for arch in norm_archetypes:
            suites.append(
                run_all_benchmarks(
                    seed=seed,
                    covering=cov,
                    archetype=arch,
                    gravity_g=gravity_g,
                    steps=steps,
                )
            )

    first = suites[0]
    all_passed = all(bool(item["passed"]) for item in suites)
    total_benchmarks = sum(int(item["benchmark_count"]) for item in suites)
    return {
        "schema": MATRIX_SCHEMA,
        "seed": int(seed),
        "coverings": norm_coverings,
        "archetypes": norm_archetypes,
        "gravity_g": float(gravity_g),
        "steps": int(steps),
        "frame_skip": FRAME_SKIP,
        "physics_xml_sha256": str(first["physics_xml_sha256"]),
        "mujoco_version": str(first["mujoco_version"]),
        "simulation_only": True,
        "physical_operation_authorized": False,
        "passed": bool(all_passed),
        "suite_count": len(suites),
        "benchmark_count": total_benchmarks,
        "suites": suites,
    }


def _assert_clean_keys(node: Any, path: str) -> None:
    if isinstance(node, dict):
        for key, val in node.items():
            if key in RAW_SAVE_TOP_KEYS:
                raise ValueError(f"Refusing to emit blocked key {key!r} at {path}")
            _assert_clean_keys(val, f"{path}.{key}")
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _assert_clean_keys(item, f"{path}[{idx}]")


def _build_default_contribution_id(
    *,
    seed: int,
    steps: int,
    coverings: tuple[str, ...],
    archetypes: tuple[str, ...],
    sim_sha: str,
    repo_sha: str,
) -> str:
    tag_input = json.dumps(
        {
            "seed": int(seed),
            "steps": int(steps),
            "coverings": list(coverings),
            "archetypes": list(archetypes),
            "sim_sha": sim_sha,
            "repo_sha": repo_sha,
        },
        sort_keys=True,
    ).encode("ascii")
    digest = hashlib.sha256(tag_input).hexdigest()[:10]
    prefix = "anthro01-covering-trade" if len(coverings) > 1 else "anthro01-bench"
    return f"{prefix}-s{int(seed)}-n{int(steps)}-{digest}"


def build_contribution_bundle(
    report: dict[str, Any],
    *,
    sim_sha: str,
    repo_sha: str,
    save_id: str | None = None,
    contribution_id: str | None = None,
    author_handle: str = "local-owner",
    author_mode: str = "single_user",
    direction: str | None = None,
    created_at: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Convert a suite or matrix benchmark report into a validated contribution bundle."""
    sim_sha_clean = _validate_git_sha40(sim_sha, "sim_sha")
    repo_sha_clean = _validate_git_sha40(repo_sha, "repo_sha")

    schema = report.get("schema")
    if schema == SUITE_SCHEMA:
        suites = [report]
        coverings = (str(report["covering"]),)
        archetypes = (str(report["archetype"]),)
    elif schema == MATRIX_SCHEMA:
        suites = list(report["suites"])
        coverings = tuple(str(c) for c in report["coverings"])
        archetypes = tuple(str(a) for a in report["archetypes"])
    else:
        raise ValueError(f"Unsupported benchmark report schema: {schema!r}")

    seed = int(report["seed"])
    steps = int(report["steps"])
    gravity_g = float(report["gravity_g"])

    resolved_direction = (
        direction
        if direction is not None
        else ("covering_trade" if len(coverings) > 1 else "benchmark_run")
    )
    resolved_created_at = (
        created_at
        if created_at is not None
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    resolved_save_id = (
        save_id
        if save_id is not None
        else f"bench-sweep:seed{seed}:steps{steps}:c{len(coverings)}xa{len(archetypes)}"
    )
    resolved_contribution_id = (
        contribution_id
        if contribution_id is not None
        else _build_default_contribution_id(
            seed=seed,
            steps=steps,
            coverings=coverings,
            archetypes=archetypes,
            sim_sha=sim_sha_clean,
            repo_sha=repo_sha_clean,
        )
    )
    resolved_notes = (
        notes
        if notes is not None
        else (
            f"Simulation-only Anthro-01 MuJoCo benchmark export "
            f"(seed={seed}, steps={steps}, gravity_g={gravity_g}, "
            f"coverings={','.join(coverings)}, archetypes={','.join(archetypes)})."
        )
    )

    runs: list[dict[str, Any]] = []
    for suite in suites:
        cov = str(suite["covering"])
        arch = str(suite["archetype"])
        for bid, res in suite["benchmarks"].items():
            run_metrics = dict(res["metrics"])
            _assert_clean_keys(run_metrics, f"metrics.runs[{len(runs)}].metrics")
            runs.append(
                {
                    "archetype": arch,
                    "benchmark_id": str(bid),
                    "covering": cov,
                    "experiment_id": str(bid),
                    "gravity_g": float(res["gravity_g"]),
                    "metrics": run_metrics,
                    "nan_free": bool(run_metrics["nan_free"]),
                    "passed": bool(res["passed"]),
                    "steps": int(res["steps"]),
                }
            )

    metrics: dict[str, Any] = {
        "all_passed": bool(report["passed"]),
        "archetypes": list(archetypes),
        "coverings": list(coverings),
        "frame_skip": int(report["frame_skip"]),
        "gravity_g": gravity_g,
        "mujoco_version": str(report["mujoco_version"]),
        "physics_xml_sha256": str(report["physics_xml_sha256"]),
        "run_count": len(runs),
        "runs": runs,
        "seed": seed,
        "steps": steps,
        "suite_schema": str(schema),
    }
    if len(coverings) == 1:
        metrics["covering"] = coverings[0]
    if len(archetypes) == 1:
        metrics["archetype"] = archetypes[0]

    _assert_clean_keys(metrics, "metrics")

    bundle: dict[str, Any] = {
        "schema": CONTRIBUTION_SCHEMA,
        "contribution_id": resolved_contribution_id,
        "created_at": resolved_created_at,
        "save_id": resolved_save_id,
        "sim_sha": sim_sha_clean,
        "repo_sha": repo_sha_clean,
        "author": {
            "handle": str(author_handle),
            "mode": str(author_mode),
        },
        "direction": resolved_direction,
        "metrics": metrics,
        "notes": resolved_notes,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "human_review_required": True,
    }

    raw_bytes = (
        json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")
    try:
        parsed = loads_strict(raw_bytes, "exported_contribution", TaskContractError)
        validate_contribution_doc(parsed, raw_bytes=raw_bytes)
    except TaskContractError as exc:
        raise ValueError(f"Exported contribution failed intake validation: {exc}") from exc
    return bundle


def export_contribution_bundle(
    out_path: Path | str,
    report: dict[str, Any],
    **kwargs: Any,
) -> Path:
    """Build, self-validate via ``validate_contribution_doc``, and write a bundle."""
    bundle = build_contribution_bundle(report, **kwargs)
    return write_json_ascii(out_path, bundle)


def _validate_output_file_target(out_path: Path, flag_name: str) -> None:
    if out_path.is_symlink():
        raise ValueError(f"{flag_name} must not target a symlink")
    if out_path.exists() and out_path.is_dir():
        raise ValueError(f"{flag_name} must be a file path, not an existing directory")


def _preflight_export_options(
    args: Any,
    coverings: tuple[str, ...],
    archetypes: tuple[str, ...],
) -> dict[str, Any]:
    """Resolve SHAs and pre-validate contribution metadata fail-closed before stepping."""
    _validate_output_file_target(args.export_contribution, "--export-contribution")
    sim_sha = args.sim_sha
    if sim_sha is None:
        if args.discover_sim_sha:
            sim_sha = resolve_git_head_sha(
                REPO_ROOT.parent / "living-settlement-sim",
                "sim_sha",
            )
        else:
            raise ValueError(
                "--export-contribution requires --sim-sha <40-hex> "
                "(or opt-in --discover-sim-sha when sibling living-settlement-sim exists)"
            )
    else:
        sim_sha = _validate_git_sha40(sim_sha, "sim_sha")

    if args.repo_sha is not None:
        repo_sha = _validate_git_sha40(args.repo_sha, "repo_sha")
    else:
        repo_sha = resolve_git_head_sha(REPO_ROOT, "repo_sha")

    created_at = (
        args.created_at
        if args.created_at is not None
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    direction = (
        args.direction
        if args.direction is not None
        else ("covering_trade" if len(coverings) > 1 else "benchmark_run")
    )
    save_id = (
        args.save_id
        if args.save_id is not None
        else f"bench-sweep:seed{args.seed}:steps{args.steps}:c{len(coverings)}xa{len(archetypes)}"
    )
    contribution_id = (
        args.contribution_id
        if args.contribution_id is not None
        else _build_default_contribution_id(
            seed=args.seed,
            steps=args.steps,
            coverings=coverings,
            archetypes=archetypes,
            sim_sha=sim_sha,
            repo_sha=repo_sha,
        )
    )
    notes = (
        args.notes
        if args.notes is not None
        else (
            f"Simulation-only Anthro-01 MuJoCo benchmark export "
            f"(seed={args.seed}, steps={args.steps}, gravity_g={args.gravity_g}, "
            f"coverings={','.join(coverings)}, archetypes={','.join(archetypes)})."
        )
    )

    # Validate the envelope metadata immediately using validate_contribution_doc so invalid
    # flags fail closed exit 2 before running any MuJoCo simulations.
    probe_doc = {
        "schema": CONTRIBUTION_SCHEMA,
        "contribution_id": contribution_id,
        "created_at": created_at,
        "save_id": save_id,
        "sim_sha": sim_sha,
        "repo_sha": repo_sha,
        "author": {"handle": args.author_handle, "mode": args.author_mode},
        "direction": direction,
        "metrics": {"run_count": 0, "runs": []},
        "notes": notes,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "human_review_required": True,
    }
    probe_bytes = (
        json.dumps(probe_doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")
    try:
        parsed_probe = loads_strict(probe_bytes, "contribution_preflight", TaskContractError)
        validate_contribution_doc(parsed_probe, raw_bytes=probe_bytes)
    except TaskContractError as exc:
        raise ValueError(f"Invalid contribution export metadata: {exc}") from exc

    return {
        "sim_sha": sim_sha,
        "repo_sha": repo_sha,
        "save_id": save_id,
        "contribution_id": contribution_id,
        "author_handle": args.author_handle,
        "author_mode": args.author_mode,
        "direction": direction,
        "created_at": created_at,
        "notes": notes,
    }


def _build_run_all_parser() -> Any:
    parser = build_benchmark_arg_parser(
        "Run all four Anthro-01 MuJoCo benchmark harnesses sequentially "
        "(single suite, multi-covering/archetype matrix, and optional settlement export)."
    )
    parser.add_argument(
        "--coverings",
        type=str,
        default=None,
        help="Comma-separated covering names or 'all' (overrides --covering).",
    )
    parser.add_argument(
        "--archetypes",
        type=str,
        default=None,
        help="Comma-separated archetype names or 'all' (overrides --archetype).",
    )
    parser.add_argument(
        "--export-contribution",
        type=Path,
        default=None,
        help="Write a validated settlement-sim/contribution/1 bundle to this path.",
    )
    parser.add_argument(
        "--sim-sha",
        type=str,
        default=None,
        help="Non-zero 40-char lowercase hex git SHA of living-settlement-sim.",
    )
    parser.add_argument(
        "--discover-sim-sha",
        action="store_true",
        help="Opt-in: resolve --sim-sha via git rev-parse HEAD in sibling living-settlement-sim.",
    )
    parser.add_argument(
        "--repo-sha",
        type=str,
        default=None,
        help="Non-zero 40-char lowercase hex git SHA of humanoid-robotics (defaults to git HEAD).",
    )
    parser.add_argument("--save-id", type=str, default=None)
    parser.add_argument("--contribution-id", type=str, default=None)
    parser.add_argument("--author-handle", type=str, default="local-owner")
    parser.add_argument(
        "--author-mode",
        type=str,
        default="single_user",
        choices=sorted(ALLOWED_AUTHOR_MODES),
    )
    parser.add_argument(
        "--direction",
        type=str,
        default=None,
        choices=sorted(ALLOWED_DIRECTIONS),
    )
    parser.add_argument("--created-at", type=str, default=None)
    parser.add_argument("--notes", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_run_all_parser()
    args = parser.parse_args(argv)
    try:
        coverings = (
            parse_selection_list(args.coverings, EXPECTED_COVERINGS, "coverings")
            if args.coverings is not None
            else (args.covering,)
        )
        archetypes = (
            parse_selection_list(args.archetypes, EXPECTED_ARCHETYPES, "archetypes")
            if args.archetypes is not None
            else (args.archetype,)
        )
        # Validate scalar parameters before preflight / stepping.
        validate_benchmark_params(
            seed=args.seed,
            covering=coverings[0],
            archetype=archetypes[0],
            gravity_g=args.gravity_g,
            steps=args.steps,
        )
        if args.out is not None:
            _validate_output_file_target(args.out, "--out")
        export_opts: dict[str, Any] | None = None
        if args.export_contribution is not None:
            export_opts = _preflight_export_options(args, coverings, archetypes)

        if len(coverings) == 1 and len(archetypes) == 1:
            report = run_all_benchmarks(
                seed=args.seed,
                covering=coverings[0],
                archetype=archetypes[0],
                gravity_g=args.gravity_g,
                steps=args.steps,
            )
        else:
            report = run_benchmark_matrix(
                seed=args.seed,
                coverings=coverings,
                archetypes=archetypes,
                gravity_g=args.gravity_g,
                steps=args.steps,
            )

        if args.export_contribution is not None and export_opts is not None:
            export_contribution_bundle(args.export_contribution, report, **export_opts)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out is not None:
        write_json_ascii(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
