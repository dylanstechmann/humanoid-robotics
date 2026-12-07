#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "mujoco-warp>=4.1.0",
#   "warp-lang>=1.20.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""MJWarp ``nworld`` batch scaling & throughput benchmark for Anthro-01.

Measures steady-state ``mjw.step`` physics throughput (environment steps/sec and
simulated realtime multiplier) across ``nworld`` batch sizes on
``robots/anthro-01/model/anthro01_physics.xml`` (416 Hill-type muscles, 424
tendons, 51 polynomial equality couplings).

- On headless Linux CPU containers (``--device cpu`` or ``--device auto`` with
  no CUDA driver), runs a compact CPU smoke sweep by default (``nworlds=1,2``).
- On an NVIDIA GPU workstation (e.g., Windows RTX 3080 16 GB VRAM), pass
  ``--device cuda --nworlds 1,4,16,64,256,1024 --steps 50 --use-cuda-graph``.

All runs are strictly simulation-only (``simulation_only: true``).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import contextlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.export_policy import DEFAULT_PHYSICS_XML_PATH  # noqa: E402
from rl.parity_mjwarp import (  # noqa: E402
    _build_initial_standing_states,
    capacities,
    check_overflow,
    put_batched,
    resolve_device,
)

SCALING_SCHEMA = "humanoid-robotics/anthro-mjwarp-scaling/1"
DEFAULT_CPU_NWORLDS: tuple[int, ...] = (1, 2)
DEFAULT_CUDA_NWORLDS: tuple[int, ...] = (1, 4, 16, 64, 256, 1024)


def parse_nworlds(spec: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive integer ``nworld`` batch sizes."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("--nworlds must specify at least one positive integer")
    values: list[int] = []
    for raw in parts:
        n = int(raw)
        if n < 1:
            raise ValueError(f"nworld must be >= 1, got {n}")
        values.append(n)
    return tuple(values)


def _describe_warp_device(device_str: str) -> str:
    try:
        dev = wp.get_device(device_str)
        name = getattr(dev, "name", None)
        return str(name) if name else device_str
    except Exception:
        return device_str


def benchmark_mjwarp_scaling(
    *,
    nworlds: Sequence[int] | None = None,
    steps: int | None = None,
    warmup_steps: int = 2,
    ctrl: float = 0.05,
    device: str = "auto",
    use_cuda_graph: bool = False,
    nconmax: int | None = None,
    njmax: int | None = None,
    physics_xml_path: Path | str = DEFAULT_PHYSICS_XML_PATH,
) -> dict[str, Any]:
    """Benchmark steady-state ``mjw.step`` throughput across ``nworlds``."""
    resolved_device = resolve_device(device)
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be >= 0")
    ctrl_val = float(ctrl)
    if not math.isfinite(ctrl_val):
        raise ValueError(f"ctrl must be finite, got {ctrl!r}")
    if nconmax is not None and int(nconmax) < 1:
        raise ValueError(f"nconmax must be >= 1, got {nconmax!r}")
    if njmax is not None and int(njmax) < 1:
        raise ValueError(f"njmax must be >= 1, got {njmax!r}")

    if nworlds is None:
        resolved_nworlds: tuple[int, ...] = (
            DEFAULT_CUDA_NWORLDS if resolved_device == "cuda" else DEFAULT_CPU_NWORLDS
        )
    else:
        resolved_nworlds = tuple(int(n) for n in nworlds)
        if not resolved_nworlds or any(n < 1 for n in resolved_nworlds):
            raise ValueError("nworlds must be a non-empty sequence of integers >= 1")

    resolved_steps = (
        int(steps)
        if steps is not None
        else (20 if resolved_device == "cuda" else 4)
    )
    if resolved_steps < 1:
        raise ValueError("steps must be >= 1")

    graph_enabled = bool(use_cuda_graph and resolved_device == "cuda")
    effective_warmup = max(1, int(warmup_steps)) if graph_enabled else int(warmup_steps)
    mjm = mujoco.MjModel.from_xml_path(str(physics_xml_path))
    dt = float(mjm.opt.timestep)

    init_states, _ = _build_initial_standing_states(mjm, steps=1, ctrl=ctrl_val)
    base_state = init_states[0]
    resolved_nconmax, resolved_njmax = capacities([base_state], nconmax, njmax)

    results: list[dict[str, Any]] = []
    for nworld in resolved_nworlds:
        states = [base_state] * nworld
        m, d = put_batched(
            mjm,
            states,
            nconmax=resolved_nconmax,
            njmax=resolved_njmax,
            device=resolved_device,
        )

        graph = None
        try:
            with wp.ScopedDevice(resolved_device):
                t_warm0 = time.perf_counter()
                for _ in range(effective_warmup):
                    mjw.step(m, d)
                wp.synchronize()
                warmup_s = max(time.perf_counter() - t_warm0, 0.0)

                if graph_enabled:
                    with wp.ScopedCapture() as capture:
                        mjw.step(m, d)
                    graph = capture.graph
                    wp.synchronize()

                t0 = time.perf_counter()
                if graph is not None:
                    for _ in range(resolved_steps):
                        wp.capture_launch(graph)
                else:
                    for _ in range(resolved_steps):
                        mjw.step(m, d)
                wp.synchronize()
                elapsed_s = max(time.perf_counter() - t0, 1e-9)

            overflow_info = check_overflow(d)
            qpos_wp = d.qpos.numpy()
            qvel_wp = d.qvel.numpy()
            qacc_wp = d.qacc.numpy()
            all_finite = bool(
                np.all(np.isfinite(qpos_wp))
                and np.all(np.isfinite(qvel_wp))
                and np.all(np.isfinite(qacc_wp))
            )
        finally:
            del graph, d, m

        total_env_steps = int(nworld * resolved_steps)
        env_steps_per_sec = float(total_env_steps / elapsed_s)
        sim_realtime_factor = float((total_env_steps * dt) / elapsed_s)
        ms_per_batch_step = float((elapsed_s / resolved_steps) * 1000.0)

        results.append(
            {
                "nworld": int(nworld),
                "steps": int(resolved_steps),
                "warmup_steps": int(effective_warmup),
                "warmup_s": round(float(warmup_s), 6),
                "elapsed_s": round(float(elapsed_s), 6),
                "ms_per_batch_step": round(ms_per_batch_step, 4),
                "env_steps_per_sec": round(env_steps_per_sec, 2),
                "sim_realtime_factor": round(sim_realtime_factor, 4),
                "nconmax": int(resolved_nconmax),
                "njmax": int(resolved_njmax),
                "overflow": overflow_info,
                "all_finite": all_finite,
            }
        )

    best_entry = max(results, key=lambda r: float(r["env_steps_per_sec"]))
    all_runs_finite = all(bool(r["all_finite"]) for r in results)

    return {
        "schema": SCALING_SCHEMA,
        "device": resolved_device,
        "device_name": _describe_warp_device(resolved_device),
        "use_cuda_graph": graph_enabled,
        "ctrl": float(ctrl),
        "model_summary": {
            "nq": int(mjm.nq),
            "nv": int(mjm.nv),
            "nu": int(mjm.nu),
            "ntendon": int(mjm.ntendon),
            "neq": int(mjm.neq),
            "timestep_s": dt,
        },
        "results": results,
        "best_nworld": int(best_entry["nworld"]),
        "peak_env_steps_per_sec": float(best_entry["env_steps_per_sec"]),
        "all_finite": all_runs_finite,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Warp compute device (default: auto; uses cuda when available else cpu).",
    )
    parser.add_argument(
        "--nworlds",
        type=str,
        default=None,
        help=(
            "Comma-separated batch sizes (default: 1,4,16,64,256,1024 on cuda; "
            "1,2 on cpu)."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Timed mjw.step iterations per nworld (default: 20 on cuda, 4 on cpu).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=2,
        help="Untimed warmup steps to exclude Warp JIT compile time (default: 2).",
    )
    parser.add_argument(
        "--ctrl",
        type=float,
        default=0.05,
        help="Constant tonic muscle activation level during rollout (default: 0.05).",
    )
    parser.add_argument(
        "--use-cuda-graph",
        action="store_true",
        help="Capture and replay mjw.step as a CUDA graph when running on --device cuda.",
    )
    parser.add_argument(
        "--nconmax",
        type=int,
        default=None,
        help="Optional per-world contact capacity override.",
    )
    parser.add_argument(
        "--njmax",
        type=int,
        default=None,
        help="Optional per-world constraint row capacity override.",
    )
    parser.add_argument(
        "--physics-xml",
        type=Path,
        default=DEFAULT_PHYSICS_XML_PATH,
        help="Path to anthro01_physics.xml.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit pure-ASCII JSON report to stdout.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional file path to write the pure-ASCII JSON scaling report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    nworlds = parse_nworlds(args.nworlds) if args.nworlds is not None else None
    wp.config.quiet = bool(args.json)
    stdout_ctx = (
        contextlib.redirect_stdout(sys.stderr)
        if args.json
        else contextlib.nullcontext()
    )
    with stdout_ctx:
        report = benchmark_mjwarp_scaling(
            nworlds=nworlds,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            ctrl=args.ctrl,
            device=args.device,
            use_cuda_graph=args.use_cuda_graph,
            nconmax=args.nconmax,
            njmax=args.njmax,
            physics_xml_path=args.physics_xml,
        )

    json_text = (
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json_text, encoding="ascii")

    if args.json:
        print(json_text, end="")
    else:
        print(
            f"MJWarp scaling ({report['device']} / {report['device_name']}, "
            f"cuda_graph={report['use_cuda_graph']}, simulation_only={report['simulation_only']}):"
        )
        for row in report["results"]:
            print(
                f"  nworld={row['nworld']:5d} | steps={row['steps']:3d} | "
                f"{row['ms_per_batch_step']:8.3f} ms/batch | "
                f"{row['env_steps_per_sec']:10.2f} env_steps/s | "
                f"{row['sim_realtime_factor']:7.4f}x RT | "
                f"finite={row['all_finite']}"
            )
        print(
            f"Peak throughput: {report['peak_env_steps_per_sec']:.2f} env_steps/s "
            f"at nworld={report['best_nworld']}"
        )

    return 0 if report["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
