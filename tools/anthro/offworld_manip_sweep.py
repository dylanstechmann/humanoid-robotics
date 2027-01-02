#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Pre-registered Gate 1 off-world QP-teacher sweep for Milestone 36 (0.00 CU).

Evaluates the three Milestone 36 off-world manipulation teacher candidates on
local float64 CPU MuJoCo 4.1.0 across two disjoint 24-trial perturbation seeds
(36101 + 36201 = 48 randomized trials per slot; strictly rejecting reserved
held-out promotion seeds {9001, 7777}) plus canonical and fail-closed checks:

1. ``modular_plastic_assembly_mars`` (0.378 g, printed_polymer, offworld_v2)
2. ``modular_plastic_assembly_moon`` (0.165 g, elastomer_rubber, offworld_v2)
3. ``sapling_planting_mars`` (0.378 g, printed_polymer, ergo_t0_pinch24_well, nursery_v2_mars)

Pre-registered Gate 1 pass bar per slot: ``>= 40/48`` (``83.3%``) combined
disjoint perturbation pass AND ``3/3`` canonical pass AND fail-closed
obstruction/limp rejection. Any slot below Gate 1 fails closed with zero Colab
compute spent.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``wood_used: false``,
``bioprinted_skin_used: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OFFWORLD_SWEEP_SCHEMA = "humanoid-robotics/anthro-offworld-manip-sweep/1"
RESERVED_HELDOUT_SEEDS: frozenset[int] = frozenset({9001, 7777})
DEFAULT_SEEDS: tuple[int, int] = (36101, 36201)
GATE1_MIN_PASS: int = 40
GATE1_TOTAL_TRIALS: int = 48

OFFWORLD_SLOTS: dict[str, dict[str, Any]] = {
    "modular_plastic_assembly_mars": {
        "task": "modular_plastic_assembly",
        "gravity_g": 0.378,
        "covering": "printed_polymer",
        "teacher_profile": "offworld_v2",
        "scene_layout": None,
        "push_range_n": (12.0, 24.0),
        "push_window_s": (6.5, 9.5),
        "canon_push_n": (20.0, 0.0, 0.0),
        "canon_push_s": 7.5,
    },
    "modular_plastic_assembly_moon": {
        "task": "modular_plastic_assembly",
        "gravity_g": 0.165,
        "covering": "elastomer_rubber",
        "teacher_profile": "offworld_v2",
        "scene_layout": None,
        "push_range_n": (8.0, 16.0),
        "push_window_s": (7.0, 10.5),
        "canon_push_n": (12.0, 0.0, 0.0),
        "canon_push_s": 8.0,
    },
    "sapling_planting_mars": {
        "task": "sapling_planting",
        "gravity_g": 0.378,
        "covering": "printed_polymer",
        "teacher_profile": "nursery_v2_mars",
        "scene_layout": "ergo_t0_pinch24_well",
        "push_range_n": (12.0, 24.0),
        "push_window_s": (16.5, 18.2),
        "canon_push_n": (20.0, 0.0, 0.0),
        "canon_push_s": 17.4,
    },
}


def validate_sweep_seeds(seeds: tuple[int, ...]) -> tuple[int, ...]:
    """Reject reserved held-out promotion seeds fail-closed (pure stdlib)."""
    out: list[int] = []
    for s in seeds:
        si = int(s)
        if si in RESERVED_HELDOUT_SEEDS:
            raise ValueError(
                f"Seed {si} is reserved for held-out promotion gates ({sorted(RESERVED_HELDOUT_SEEDS)})"
            )
        out.append(si)
    if len(set(out)) != len(out):
        raise ValueError(f"Sweep seeds must be disjoint, got {out}")
    return tuple(out)


def build_slot_perturbation_specs(
    slot_name: str,
    *,
    seed: int,
    trials: int = 24,
) -> list[dict[str, Any]]:
    """Build deterministic off-world perturbation specs for Gate 1 (pure stdlib)."""
    if slot_name not in OFFWORLD_SLOTS:
        raise ValueError(f"Unknown off-world slot {slot_name!r}; expected {tuple(OFFWORLD_SLOTS)}")
    validate_sweep_seeds((int(seed),))
    cfg = OFFWORLD_SLOTS[slot_name]
    task = str(cfg["task"])
    slot_idx = list(OFFWORLD_SLOTS.keys()).index(slot_name)
    rng = random.Random(int(seed) * 1009 + slot_idx * 131)
    pmin, pmax = cfg["push_range_n"]
    t0, t1 = cfg["push_window_s"]
    specs: list[dict[str, Any]] = []
    for i in range(int(trials)):
        has_push = i % 2 == 1
        pmag = rng.uniform(float(pmin), float(pmax)) if has_push else 0.0
        pang = rng.uniform(0.0, 2.0 * math.pi) if has_push else 0.0
        pf = [
            round(pmag * math.cos(pang), 3),
            round(pmag * math.sin(pang), 3),
            0.0,
        ]
        pt = round(rng.uniform(float(t0), float(t1)), 3) if has_push else 0.0
        pd = 0.15 if has_push else 0.0
        if task == "modular_plastic_assembly":
            specs.append(
                {
                    "name": f"{slot_name}_s{seed}_r{i:02d}",
                    "slot": slot_name,
                    "dx_m": round(rng.uniform(-0.005, 0.005), 6),
                    "dy_m": round(rng.uniform(-0.004, 0.004), 6),
                    "mass_scale": round(rng.uniform(0.95, 1.55), 4),
                    "push_force_n": pf,
                    "push_start_s": pt,
                    "push_duration_s": pd,
                }
            )
        else:
            specs.append(
                {
                    "name": f"{slot_name}_s{seed}_r{i:02d}",
                    "slot": slot_name,
                    "dx_m": round(rng.uniform(-0.0024, 0.0024), 6),
                    "dy_m": round(rng.uniform(-0.0024, 0.0024), 6),
                    "mass_scale": round(rng.uniform(0.95, 1.18), 4),
                    "push_force_n": pf,
                    "push_start_s": pt,
                    "push_duration_s": pd,
                }
            )
    return specs


def build_slot_canonical_specs(slot_name: str) -> list[dict[str, Any]]:
    """Build 3 canonical trials matching evaluation anchors (pure stdlib)."""
    cfg = OFFWORLD_SLOTS[slot_name]
    task = str(cfg["task"])
    cp = list(cfg["canon_push_n"])
    ct = float(cfg["canon_push_s"])
    if task == "modular_plastic_assembly":
        return [
            {
                "name": f"{slot_name}_canon_nominal",
                "slot": slot_name,
                "dx_m": 0.0,
                "dy_m": 0.0,
                "mass_scale": 1.0,
                "push_force_n": [0.0, 0.0, 0.0],
                "push_start_s": 0.0,
                "push_duration_s": 0.0,
            },
            {
                "name": f"{slot_name}_canon_heavy_panel",
                "slot": slot_name,
                "dx_m": 0.0,
                "dy_m": 0.0,
                "mass_scale": 1.50,
                "push_force_n": [0.0, 0.0, 0.0],
                "push_start_s": 0.0,
                "push_duration_s": 0.0,
            },
            {
                "name": f"{slot_name}_canon_perturbed_nudge",
                "slot": slot_name,
                "dx_m": 0.004,
                "dy_m": -0.003,
                "mass_scale": 1.0,
                "push_force_n": cp,
                "push_start_s": ct,
                "push_duration_s": 0.15,
            },
        ]
    return [
        {
            "name": f"{slot_name}_canon_nominal",
            "slot": slot_name,
            "dx_m": 0.0,
            "dy_m": 0.0,
            "mass_scale": 1.0,
            "push_force_n": [0.0, 0.0, 0.0],
            "push_start_s": 0.0,
            "push_duration_s": 0.0,
        },
        {
            "name": f"{slot_name}_canon_perturbed_wet",
            "slot": slot_name,
            "dx_m": 0.002,
            "dy_m": -0.002,
            "mass_scale": 1.15,
            "push_force_n": [0.0, 0.0, 0.0],
            "push_start_s": 0.0,
            "push_duration_s": 0.0,
        },
        {
            "name": f"{slot_name}_canon_mid_tamp_nudge",
            "slot": slot_name,
            "dx_m": 0.0,
            "dy_m": 0.0,
            "mass_scale": 1.0,
            "push_force_n": cp,
            "push_start_s": ct,
            "push_duration_s": 0.15,
        },
    ]


def _eval_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Run one Gate 1 teacher evaluation on float64 CPU MuJoCo 4.1.0."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import mujoco

    from rl.distill_assembly_policy import _step_assembly_episode
    from tools.anthro import (
        env_covering_suite as ecs,
        modular_plastic_assembly_qp as mpa,
        safety_harness_rig as shr,
        sapling_planting_qp as spp,
        workbench_reach_qp as wqp,
    )

    def _compile_retry(spec_obj: Any) -> Any:
        for attempt in range(4):
            try:
                return spec_obj.compile()
            except ValueError:
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
        raise RuntimeError("unreachable")

    slot_name = str(job["slot"])
    cfg = OFFWORLD_SLOTS[slot_name]
    task = str(cfg["task"])
    g = float(cfg["gravity_g"])
    cov = str(cfg["covering"])
    prof = str(job.get("teacher_profile") or cfg["teacher_profile"])
    scene_layout = job.get("scene_layout") or cfg["scene_layout"]
    kind = str(job.get("kind", "normal"))

    if kind == "fail_closed_blocked":
        if task == "modular_plastic_assembly":
            r = mpa.run_modular_assembly_trial(
                mpa.ModularAssemblyTrialSpec(
                    name=str(job["name"]),
                    gravity_g=g,
                    covering=cov,
                    include_pin_stage=False,
                    slot_obstructed=True,
                    expect_pass=False,
                    expect_tether_arrest=False,
                    teacher_profile=prof,
                    use_initial_pose_feedback=True,
                    scene_layout=str(scene_layout or mpa.DEFAULT_ASSEMBLY_SCENE_LAYOUT),
                )
            )
            return {
                "name": str(job["name"]),
                "slot": slot_name,
                "kind": kind,
                "rejected": bool(not r["passed"] and r["expectation_met"]),
            }
        r = spp.run_sapling_planting_trial(
            spp.SaplingPlantingTrialSpec(
                name=str(job["name"]),
                gravity_g=g,
                covering=cov,
                cavity_blocked=True,
                expect_pass=False,
                expect_tether_arrest=False,
                scene_layout=str(cfg["scene_layout"]),
                teacher_profile=prof,
                stage2_high_clearance=True,
            )
        )
        return {
            "name": str(job["name"]),
            "slot": slot_name,
            "kind": kind,
            "rejected": bool(not r["passed"] and r["expectation_met"]),
        }

    if kind == "fail_closed_limp":
        if task == "modular_plastic_assembly":
            r = mpa.run_modular_assembly_trial(
                mpa.ModularAssemblyTrialSpec(
                    name=str(job["name"]),
                    gravity_g=g,
                    covering=cov,
                    include_pin_stage=False,
                    mode="tonic_limp",
                    duration_s=2.60,
                    expect_pass=False,
                    expect_tether_arrest=True,
                    scene_layout=str(scene_layout or mpa.DEFAULT_ASSEMBLY_SCENE_LAYOUT),
                )
            )
        else:
            r = spp.run_sapling_planting_trial(
                spp.SaplingPlantingTrialSpec(
                    name=str(job["name"]),
                    gravity_g=g,
                    covering=cov,
                    mode="tonic_limp",
                    duration_s=2.60,
                    expect_pass=False,
                    expect_tether_arrest=True,
                    scene_layout=str(cfg["scene_layout"]),
                )
            )
        return {
            "name": str(job["name"]),
            "slot": slot_name,
            "kind": kind,
            "rejected": bool(not r["passed"] and r["expectation_met"]),
            "tether_peak_n": float(r.get("tether_peak_tension_n", 0.0)),
        }

    rig = json.loads((REPO_ROOT / "robots/anthro-01/model/rig-manifest.json").read_text(encoding="ascii"))
    topo = wqp.build_coupling_topology(rig)
    dx = float(job["dx_m"])
    dy = float(job["dy_m"])
    ms = float(job["mass_scale"])
    pf = tuple(float(v) for v in job["push_force_n"])
    pt = float(job["push_start_s"])
    pd = float(job["push_duration_s"])

    if task == "modular_plastic_assembly":
        spec, _ = mpa.build_modular_assembly_scene_spec(
            gravity_g=g,
            covering=cov,
            panel_mass_kg=mpa.PANEL_DEFAULT_MASS_KG * ms,
            panel_dx_m=dx,
            panel_dy_m=dy,
            include_pin_stage=False,
            scene_layout=str(scene_layout or mpa.DEFAULT_ASSEMBLY_SCENE_LAYOUT),
            lod="lod0",
        )
        m = _compile_retry(spec)
        ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=g)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        rcfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            court_protection=True,
            court_covering=cov,
            gravity_g=g,
        )
        mon = shr.SafetyRigMonitor(m, rcfg)
        mon.reset()
        ctrl = mpa.UnweldedModularAssemblyController(
            m,
            topo,
            data_ref=d,
            covering=cov,
            gravity_g=g,
            include_pin_stage=False,
            use_initial_pose_feedback=True,
            teacher_profile=prof,
        )
        ctrl.reset(0.02, 0.0, data=d)
        res = _step_assembly_episode(
            task="modular_plastic_assembly",
            model=m,
            data=d,
            monitor=mon,
            compiled=None,
            teacher=ctrl,
            beta=1.0,
            total_steps=int(ctrl.total_steps) + 40,
            gravity_g=g,
            covering=cov,
            push_force_n=pf,
            push_start_s=pt,
            push_duration_s=pd,
            collect=False,
        )
    else:
        spec, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=g,
            covering=cov,
            sapling_mass_scale=ms,
            sapling_dx_m=dx,
            sapling_dy_m=dy,
            scene_layout=str(cfg["scene_layout"]),
            lod="lod0",
        )
        m = _compile_retry(spec)
        ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=g)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        rcfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.30,
            court_protection=True,
            court_covering=cov,
            gravity_g=g,
        )
        mon = shr.SafetyRigMonitor(m, rcfg)
        mon.reset()
        ctrl = spp.UnweldedSaplingPlantingController(
            m,
            topo,
            data_ref=d,
            covering=cov,
            gravity_g=g,
            use_initial_pose_feedback=True,
            teacher_profile=prof,
            stage1_reactive_grasp=False,
            stage2_high_clearance=True,
        )
        ctrl.reset(0.02, 0.0)
        res = _step_assembly_episode(
            task="sapling_planting",
            model=m,
            data=d,
            monitor=mon,
            compiled=None,
            teacher=ctrl,
            beta=1.0,
            total_steps=int(ctrl.total_steps) + 30,
            gravity_g=g,
            covering=cov,
            push_force_n=pf,
            push_start_s=pt,
            push_duration_s=pd,
            collect=False,
        )
    out = dict(res)
    out["name"] = str(job["name"])
    out["slot"] = slot_name
    out["kind"] = kind
    out["seed_group"] = job.get("seed_group", "")
    return out


def run_offworld_sweep(
    *,
    slots: tuple[str, ...] = tuple(OFFWORLD_SLOTS.keys()),
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    trials_per_seed: int = 24,
    workers: int = 15,
    moon_teacher_profile: str | None = None,
    moon_scene_layout: str | None = None,
    mars_sapling_teacher_profile: str | None = None,
) -> dict[str, Any]:
    """Run pre-registered Gate 1 float64 sweeps across off-world slots."""
    valid_seeds = validate_sweep_seeds(tuple(int(s) for s in seeds))
    t0 = time.monotonic()

    slot_profiles: dict[str, str] = {}
    slot_layouts: dict[str, str | None] = {}
    for slot_name in slots:
        if slot_name not in OFFWORLD_SLOTS:
            raise ValueError(f"Unknown off-world slot {slot_name!r}")
        prof = str(OFFWORLD_SLOTS[slot_name]["teacher_profile"])
        lay = OFFWORLD_SLOTS[slot_name]["scene_layout"]
        if slot_name == "modular_plastic_assembly_moon":
            from tools.anthro import modular_plastic_assembly_qp as mpa

            if moon_teacher_profile is not None:
                prof = mpa.resolve_modular_teacher_profile(str(moon_teacher_profile))
            if moon_scene_layout is not None:
                lay = mpa.resolve_assembly_scene_layout(str(moon_scene_layout))
        if slot_name == "sapling_planting_mars" and mars_sapling_teacher_profile is not None:
            from tools.anthro import sapling_planting_qp as spp

            prof = spp.resolve_sapling_teacher_profile(str(mars_sapling_teacher_profile))
        slot_profiles[slot_name] = prof
        slot_layouts[slot_name] = lay

    jobs: list[dict[str, Any]] = []
    for slot_name in slots:
        prof = slot_profiles[slot_name]
        lay = slot_layouts[slot_name]
        for sp in build_slot_canonical_specs(slot_name):
            j = dict(sp)
            j["kind"] = "canonical"
            j["seed_group"] = "canonical"
            j["teacher_profile"] = prof
            j["scene_layout"] = lay
            jobs.append(j)
        jobs.append(
            {
                "name": f"{slot_name}_blocked_reject",
                "slot": slot_name,
                "kind": "fail_closed_blocked",
                "teacher_profile": prof,
                "scene_layout": lay,
            }
        )
        jobs.append(
            {
                "name": f"{slot_name}_limp_arrest",
                "slot": slot_name,
                "kind": "fail_closed_limp",
                "teacher_profile": prof,
                "scene_layout": lay,
            }
        )
        for s in valid_seeds:
            for sp in build_slot_perturbation_specs(slot_name, seed=s, trials=int(trials_per_seed)):
                j = dict(sp)
                j["kind"] = "sweep"
                j["seed_group"] = str(s)
                j["teacher_profile"] = prof
                j["scene_layout"] = lay
                jobs.append(j)

    if int(workers) > 1 and len(jobs) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx) as ex:
            results = list(ex.map(_eval_worker, jobs))
    else:
        results = [_eval_worker(j) for j in jobs]

    slot_reports: dict[str, Any] = {}
    for slot_name in slots:
        cfg = OFFWORLD_SLOTS[slot_name]
        s_res = [r for r in results if r["slot"] == slot_name]
        canon = [r for r in s_res if r["kind"] == "canonical"]
        blocked = [r for r in s_res if r["kind"] == "fail_closed_blocked"][0]
        limp = [r for r in s_res if r["kind"] == "fail_closed_limp"][0]
        sweep = [r for r in s_res if r["kind"] == "sweep"]

        canon_passed = sum(1 for r in canon if bool(r["passed"]))
        sweep_passed = sum(1 for r in sweep if bool(r["passed"]))
        by_seed: dict[str, dict[str, int]] = {}
        for s in valid_seeds:
            sub = [r for r in sweep if r["seed_group"] == str(s)]
            by_seed[str(s)] = {
                "passed": sum(1 for r in sub if bool(r["passed"])),
                "total": len(sub),
            }
        min_req = int(math.ceil(GATE1_MIN_PASS / float(GATE1_TOTAL_TRIALS) * len(sweep)))
        gate1_passed = bool(
            canon_passed == len(canon)
            and bool(blocked["rejected"])
            and bool(limp["rejected"])
            and sweep_passed >= min_req
        )
        xy_vals = [float(r["xy_err_mm"]) for r in sweep]
        summary_entry: dict[str, Any] = {
            "task": str(cfg["task"]),
            "gravity_g": float(cfg["gravity_g"]),
            "covering": str(cfg["covering"]),
            "teacher_profile": str(slot_profiles[slot_name]),
            "scene_layout": slot_layouts[slot_name],
            "canonical_passed": canon_passed,
            "canonical_total": len(canon),
            "blocked_rejected": bool(blocked["rejected"]),
            "limp_arrested": bool(limp["rejected"]),
            "sweep_passed": sweep_passed,
            "sweep_total": len(sweep),
            "sweep_min_required": min_req,
            "sweep_pass_rate": round(sweep_passed / float(max(1, len(sweep))), 4),
            "by_seed": by_seed,
            "median_xy_err_mm": round(statistics.median(xy_vals), 3) if xy_vals else 0.0,
            "gate1_passed": gate1_passed,
            "canonical_trials": canon,
        }
        if str(cfg["task"]) == "sapling_planting":
            rb_vals = [float(r.get("peak_rb_n", 0.0)) for r in sweep]
            pass_rb = [float(r.get("peak_rb_n", 0.0)) for r in sweep if bool(r["passed"])]
            summary_entry["median_peak_rb_n"] = round(statistics.median(rb_vals), 2) if rb_vals else 0.0
            summary_entry["frac_passing_rb_le_80"] = (
                round(sum(1 for x in pass_rb if x <= 80.0) / float(len(pass_rb)), 4)
                if pass_rb
                else 0.0
            )
        slot_reports[slot_name] = summary_entry

    return {
        "schema": OFFWORLD_SWEEP_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_used": False,
        "bioprinted_skin_used": False,
        "seeds": list(valid_seeds),
        "trials_per_seed": int(trials_per_seed),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "gate1_passing_slots": [nm for nm, rep in slot_reports.items() if rep["gate1_passed"]],
        "gate1_failed_slots": [nm for nm, rep in slot_reports.items() if not rep["gate1_passed"]],
        "slots": slot_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Milestone 36 Gate 1 off-world manipulation QP-teacher sweep (0.00 CU)."
    )
    parser.add_argument(
        "--slots",
        type=str,
        default="all",
        help="Comma-separated slot names or 'all'.",
    )
    parser.add_argument("--seeds", type=str, default="36101,36201")
    parser.add_argument("--trials-per-seed", type=int, default=24)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument(
        "--moon-teacher-profile",
        type=str,
        default="offworld_v2",
        help="Optional teacher_profile override for modular_plastic_assembly_moon (default: offworld_v2).",
    )
    parser.add_argument(
        "--moon-scene-layout",
        type=str,
        default=None,
        help="Optional scene_layout override for modular_plastic_assembly_moon (default: v1).",
    )
    parser.add_argument(
        "--mars-sapling-teacher-profile",
        type=str,
        default="nursery_v2_mars",
        help="Optional teacher_profile override for sapling_planting_mars (default: nursery_v2_mars).",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    slot_list = (
        tuple(OFFWORLD_SLOTS.keys())
        if args.slots.strip().lower() == "all"
        else tuple(s.strip() for s in args.slots.split(",") if s.strip())
    )
    seed_list = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    report = run_offworld_sweep(
        slots=slot_list,
        seeds=seed_list,
        trials_per_seed=int(args.trials_per_seed),
        workers=int(args.workers),
        moon_teacher_profile=str(args.moon_teacher_profile),
        moon_scene_layout=args.moon_scene_layout,
        mars_sapling_teacher_profile=str(args.mars_sapling_teacher_profile),
    )
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="ascii")
    for nm, rep in report["slots"].items():
        print(
            f"{nm:32s} canon={rep['canonical_passed']}/{rep['canonical_total']} "
            f"blk={rep['blocked_rejected']} limp={rep['limp_arrested']} "
            f"sweep={rep['sweep_passed']}/{rep['sweep_total']} ({rep['sweep_pass_rate']*100:.1f}%) "
            f"med_xy={rep['median_xy_err_mm']:.2f}mm gate1={rep['gate1_passed']}"
        )
    print(f"Gate 1 passing slots: {report['gate1_passing_slots']} ({report['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
