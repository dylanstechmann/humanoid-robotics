#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Pre-registered QP-teacher ergonomic layout sweep for sapling_planting (M34/M35).

Evaluates declared sapling_planting scene layouts (M34 pickup tray x printable
flanged pot x planter funnel, plus M35 printable PETG pinch-neck pot x tapered
octagonal planting well) under selected zero-oracle QP teacher profiles (`v1`
or `nursery_v2`) and unmodified pass/crush thresholds on local float64 CPU
MuJoCo 4.1.0.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import heldout_eval as he  # noqa: E402
from tools.anthro import sapling_planting_qp as spp  # noqa: E402

SWEEP_SCHEMA = "humanoid-robotics/sapling-layout-sweep/1"
FORBIDDEN_SWEEP_SEEDS: frozenset[int] = frozenset({9001, 7777})

FORBIDDEN_SETTLE_GEOMS: frozenset[str] = frozenset(
    {
        "planter_soil_bed_floor",
        "planter_wall_nx",
        "planter_wall_px",
        "planter_wall_ny",
        "planter_wall_py",
        "planter_soil_tamp_pad_l",
        "planter_soil_tamp_pad_r",
        "planter_funnel_nx",
        "planter_funnel_px",
        "planter_funnel_ny",
        "planter_funnel_py",
        *spp.PLANTING_WELL_GEOM_NAMES,
    }
)


def _compile_retry(spec_obj: Any) -> Any:
    """Compile MjSpec with brief retry on transient host-mount mesh read hiccups."""
    for attempt in range(4):
        try:
            return spec_obj.compile()
        except ValueError:
            if attempt == 3:
                raise
            time.sleep(0.05 * (attempt + 1))
    raise RuntimeError("unreachable")


def _derive_failure_reasons(res: dict[str, Any], *, covering: str) -> list[str]:
    """Derive human-readable failure tags matching distill_assembly_policy thresholds."""
    reasons: list[str] = []
    if not bool(res.get("nan_free", False)):
        reasons.append("nonfinite_state")
    if float(res.get("max_lift_mm", 0.0)) < 50.0:
        reasons.append("insufficient_lift")
    if float(res.get("xy_err_mm", 999.0)) > 36.0:
        reasons.append("outside_cavity_xy")
    if float(res.get("z_err_mm", 999.0)) > 18.0:
        reasons.append("not_seated_z")
    if float(res.get("upright_cos", 0.0)) < 0.96:
        reasons.append("stem_tilt")
    if float(res.get("peak_rb_n", 999.0)) > 85.0:
        reasons.append("rootball_crush_gt_85n")
    if int(res.get("tamp_l", 0)) <= 0 or int(res.get("tamp_r", 0)) <= 0:
        reasons.append("missing_bilateral_tamp")
    if float(res.get("crouch_mm", 0.0)) < 12.0:
        reasons.append("crouch_lt_12mm")
    if float(res.get("min_pelvis_z_m", 0.0)) < 0.78:
        reasons.append("pelvis_collapse")
    if float(res.get("end_pelvis_tilt_deg", 999.0)) > 8.5:
        reasons.append("end_tilt_gt_8p5")
    if float(res.get("peak_tether_tension_n", 999.0)) > 1.0:
        reasons.append("tether_engaged")
    if covering == "elastomer_rubber" and int(res.get("non_rubber_floor_contacts", 0)) > 0:
        reasons.append("non_rubber_floor_contact")
    if not bool(res.get("passed", False)) and not reasons:
        reasons.append("floor_drop_or_tamp_force_or_recovery")
    return reasons


def check_layout_static_feasibility(scene_layout: str) -> dict[str, Any]:
    """Check compilation and 0.5 s tonic settle feasibility for one layout."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import mujoco

    from tools.anthro import compose_anthro_scene, env_covering_suite as ecs

    wb_z = float(compose_anthro_scene.WORKBENCH_SURFACE_Z)
    spec, _ = spp.build_sapling_planting_scene_spec(
        gravity_g=1.0,
        covering="elastomer_rubber",
        scene_layout=scene_layout,
        lod="lod0",
    )
    m = _compile_retry(spec)
    ecs.apply_non_bio_covering_and_gravity(m, covering="elastomer_rubber", gravity_g=1.0)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    pot_gids = spp.sapling_pot_geom_ids(m)
    sap_bid = int(m.body(spp.SAPLING_BODY_NAME).id)
    d.ctrl[:] = 0.05
    illegal_contacts: set[str] = set()
    for _ in range(250):
        mujoco.mj_step(m, d)
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in pot_gids or g2 in pot_gids:
                other = g2 if g1 in pot_gids else g1
                oname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                if oname in FORBIDDEN_SETTLE_GEOMS:
                    illegal_contacts.add(oname)
    z_err_m = abs(float(d.body(sap_bid).xpos[2]) - wb_z)
    up_cos = float(d.body(sap_bid).xmat.reshape(3, 3)[2, 2])
    feasible = bool(z_err_m < 0.003 and up_cos >= 0.999 and not illegal_contacts)
    return {
        "layout": scene_layout,
        "feasible": feasible,
        "z_err_mm": round(z_err_m * 1000.0, 4),
        "upright_cos": round(up_cos, 6),
        "illegal_contacts": sorted(illegal_contacts),
    }


def run_teacher_trial(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one zero-oracle QP-teacher sapling_planting rollout on float64 CPU."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import mujoco

    from rl.distill_assembly_policy import _step_assembly_episode
    from tools.anthro import (
        env_covering_suite as ecs,
        safety_harness_rig as shr,
        workbench_reach_qp as wqp,
    )

    name = str(payload["name"])
    kind = str(payload["kind"])
    layout = str(payload["layout"])
    g = float(payload["gravity_g"])
    cov = str(payload["covering"])
    ms = float(payload["sapling_mass_scale"])
    dx = float(payload["sapling_dx_m"])
    dy = float(payload["sapling_dy_m"])
    cb = bool(payload.get("cavity_blocked", False))
    hc = bool(payload["stage2_high_clearance"])
    teacher_profile = spp.resolve_sapling_teacher_profile(
        str(payload.get("teacher_profile", spp.DEFAULT_SAPLING_TEACHER_PROFILE))
    )
    pf = tuple(float(v) for v in payload["push_force_n"])
    pt = float(payload["push_start_s"])
    pd = float(payload["push_duration_s"])

    spec, _ = spp.build_sapling_planting_scene_spec(
        gravity_g=g,
        covering=cov,
        sapling_mass_scale=ms,
        sapling_dx_m=dx,
        sapling_dy_m=dy,
        cavity_blocked=cb,
        scene_layout=layout,
        lod="lod0",
    )
    m = _compile_retry(spec)
    ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=g)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    rig_cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.30,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering=cov,
        gravity_g=g,
    )
    mon = shr.SafetyRigMonitor(m, rig_cfg)
    mon.reset()
    teacher = spp.UnweldedSaplingPlantingController(
        m,
        wqp.build_coupling_topology(),
        data_ref=d,
        covering=cov,
        gravity_g=g,
        use_initial_pose_feedback=False,
        stage2_high_clearance=hc,
        teacher_profile=teacher_profile,
    )
    teacher.reset(0.05, 0.0)
    res = _step_assembly_episode(
        task="sapling_planting",
        model=m,
        data=d,
        monitor=mon,
        compiled=None,
        teacher=teacher,
        beta=1.0,
        total_steps=int(teacher.total_steps) + 30,
        gravity_g=g,
        covering=cov,
        push_force_n=pf,
        push_start_s=pt,
        push_duration_s=pd,
        collect=False,
    )
    failures = _derive_failure_reasons(res, covering=cov)
    return {
        "name": name,
        "kind": kind,
        "layout": layout,
        "passed": bool(res["passed"]),
        "nan_free": bool(res["nan_free"]),
        "xy_err_mm": float(res["xy_err_mm"]),
        "z_err_mm": float(res["z_err_mm"]),
        "upright_cos": float(res["upright_cos"]),
        "max_lift_mm": float(res["max_lift_mm"]),
        "peak_rb_n": float(res["peak_rb_n"]),
        "tamp_l": int(res["tamp_l"]),
        "tamp_r": int(res["tamp_r"]),
        "crouch_mm": float(res["crouch_mm"]),
        "min_pelvis_z_m": float(res["min_pelvis_z_m"]),
        "end_pelvis_tilt_deg": float(res["end_pelvis_tilt_deg"]),
        "peak_tether_tension_n": float(res["peak_tether_tension_n"]),
        "failure_reasons": failures,
    }


def _fixed_trial_payloads(
    layout: str, *, hc: bool, teacher_profile: str = spp.DEFAULT_SAPLING_TEACHER_PROFILE
) -> list[dict[str, Any]]:
    specs = (
        ("canonical_nominal", 1.0, "elastomer_rubber", 1.0, 0.0, 0.0, False, (0.0, 0.0, 0.0), 0.0, 0.0),
        ("canonical_wet", 1.0, "elastomer_rubber", 1.15, 0.002, -0.002, False, (0.0, 0.0, 0.0), 0.0, 0.0),
        ("canonical_mid_tamp_nudge", 1.0, "elastomer_rubber", 1.0, 0.0, 0.0, False, (30.0, 0.0, 0.0), 11.40, 0.15),
        ("mars", 0.378, "printed_polymer", 1.0, 0.0, 0.0, False, (0.0, 0.0, 0.0), 0.0, 0.0),
        ("blocked_cavity", 1.0, "elastomer_rubber", 1.0, 0.0, 0.0, True, (0.0, 0.0, 0.0), 0.0, 0.0),
    )
    return [
        {
            "name": nm,
            "kind": "fixed",
            "layout": layout,
            "gravity_g": g,
            "covering": cov,
            "sapling_mass_scale": ms,
            "sapling_dx_m": dx,
            "sapling_dy_m": dy,
            "cavity_blocked": cb,
            "stage2_high_clearance": hc,
            "teacher_profile": teacher_profile,
            "push_force_n": list(pf),
            "push_start_s": pt,
            "push_duration_s": pd,
        }
        for nm, g, cov, ms, dx, dy, cb, pf, pt, pd in specs
    ]


def _sweep_trial_payloads(
    layout: str,
    *,
    seed: int,
    trials: int,
    hc: bool,
    teacher_profile: str = spp.DEFAULT_SAPLING_TEACHER_PROFILE,
) -> list[dict[str, Any]]:
    if int(seed) in FORBIDDEN_SWEEP_SEEDS:
        raise ValueError(
            f"Forbidden sweep seed {seed!r}; seeds {sorted(FORBIDDEN_SWEEP_SEEDS)} are reserved for held-out gates"
        )
    if int(trials) <= 0:
        return []
    raw_specs = he.heldout_specs("sapling_planting", seed=int(seed), num_trials=int(trials))
    return [
        {
            "name": str(sp["name"]),
            "kind": "sweep",
            "layout": layout,
            "gravity_g": float(sp["gravity_g"]),
            "covering": str(sp["covering"]),
            "sapling_mass_scale": float(sp["mass_scale"]),
            "sapling_dx_m": float(sp["dx_m"]),
            "sapling_dy_m": float(sp["dy_m"]),
            "cavity_blocked": False,
            "stage2_high_clearance": hc,
            "teacher_profile": teacher_profile,
            "push_force_n": list(sp["push_force_n"]),
            "push_start_s": float(sp["push_start_s"]),
            "push_duration_s": float(sp["push_duration_s"]),
        }
        for sp in raw_specs
    ]


def parse_layout_list(raw: str) -> list[str]:
    """Parse --layouts ('all', 'm34', 'm35', or comma-separated layout names)."""
    key = raw.strip().lower()
    if key == "all":
        return list(spp.SAPLING_SCENE_LAYOUTS.keys())
    if key == "m34":
        return list(spp.M34_SAPLING_LAYOUTS)
    if key == "m35":
        return ["v1", *spp.M35_SAPLING_LAYOUTS]
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ValueError("Empty --layouts list")
    for nm in names:
        spp.resolve_sapling_scene_layout(nm)
    return names


def run_sweep(
    *,
    layouts: list[str],
    seed: int = 35101,
    trials: int = 24,
    include_fixed: bool = True,
    stage2_high_clearance: bool = True,
    teacher_profile: str = spp.DEFAULT_SAPLING_TEACHER_PROFILE,
    feasibility_only: bool = False,
    workers: int = 15,
) -> dict[str, Any]:
    """Run static feasibility + parallel QP-teacher sweep across declared layouts."""
    resolved_profile = spp.resolve_sapling_teacher_profile(teacher_profile)
    if int(seed) in FORBIDDEN_SWEEP_SEEDS:
        raise ValueError(
            f"Forbidden sweep seed {seed!r}; seeds {sorted(FORBIDDEN_SWEEP_SEEDS)} are reserved for held-out gates"
        )
    t0 = time.monotonic()
    ctx = multiprocessing.get_context("spawn")

    # Step 1: static feasibility per layout.
    feas_map: dict[str, dict[str, Any]] = {}
    if int(workers) > 1 and len(layouts) > 1:
        with ProcessPoolExecutor(
            max_workers=min(int(workers), len(layouts)), mp_context=ctx
        ) as ex:
            for rec in ex.map(check_layout_static_feasibility, layouts):
                feas_map[str(rec["layout"])] = rec
    else:
        for lname in layouts:
            feas_map[lname] = check_layout_static_feasibility(lname)

    if feasibility_only:
        return {
            "schema": SWEEP_SCHEMA,
            "simulation_only": True,
            "physical_operation_authorized": False,
            "manufacturing_release": False,
            "protective_functions_qualified": False,
            "wood_used": False,
            "bioprinted_skin_used": False,
            "feasibility_only": True,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "feasibility": feas_map,
            "all_feasible": all(bool(r["feasible"]) for r in feas_map.values()),
        }

    feasible_layouts = [nm for nm in layouts if bool(feas_map[nm]["feasible"])]
    jobs: list[dict[str, Any]] = []
    for lname in feasible_layouts:
        if include_fixed:
            jobs.extend(
                _fixed_trial_payloads(
                    lname, hc=stage2_high_clearance, teacher_profile=resolved_profile
                )
            )
        jobs.extend(
            _sweep_trial_payloads(
                lname,
                seed=int(seed),
                trials=int(trials),
                hc=stage2_high_clearance,
                teacher_profile=resolved_profile,
            )
        )

    results_by_layout: dict[str, list[dict[str, Any]]] = {nm: [] for nm in layouts}
    total_jobs = len(jobs)
    done_jobs = 0
    if int(workers) > 1 and total_jobs > 1:
        with ProcessPoolExecutor(
            max_workers=min(int(workers), total_jobs), mp_context=ctx
        ) as ex:
            futs = [ex.submit(run_teacher_trial, j) for j in jobs]
            for fut in as_completed(futs):
                rec = fut.result()
                results_by_layout[str(rec["layout"])].append(rec)
                done_jobs += 1
                if done_jobs % 30 == 0 or done_jobs == total_jobs:
                    elapsed = time.monotonic() - t0
                    print(
                        f"[sweep] {done_jobs}/{total_jobs} trials complete ({elapsed:.1f}s)",
                        flush=True,
                    )
    else:
        for j in jobs:
            rec = run_teacher_trial(j)
            results_by_layout[str(rec["layout"])].append(rec)
            done_jobs += 1

    layout_summaries: dict[str, Any] = {}
    for lname in layouts:
        spec_obj = spp.resolve_sapling_scene_layout(lname)
        recs = results_by_layout[lname]
        fixed_recs = sorted(
            [r for r in recs if r["kind"] == "fixed"], key=lambda r: str(r["name"])
        )
        sweep_recs = sorted(
            [r for r in recs if r["kind"] == "sweep"], key=lambda r: str(r["name"])
        )
        sweep_passed = sum(1 for r in sweep_recs if bool(r["passed"]))
        sweep_total = len(sweep_recs)
        rb_vals = [float(r["peak_rb_n"]) for r in sweep_recs]
        med_rb = round(float(statistics.median(rb_vals)), 3) if rb_vals else 0.0
        frac_rb_le_80 = (
            round(sum(1 for v in rb_vals if v <= 80.0) / float(len(rb_vals)), 4)
            if rb_vals
            else 0.0
        )
        fail_counts: Counter[str] = Counter()
        for r in sweep_recs:
            if not bool(r["passed"]):
                for reason in r["failure_reasons"]:
                    fail_counts[str(reason)] += 1

        fixed_map = {str(r["name"]): r for r in fixed_recs}
        fixed_summary: dict[str, Any] | None = None
        if include_fixed and fixed_recs:
            canon_names = ("canonical_nominal", "canonical_wet", "canonical_mid_tamp_nudge")
            canon_passed = sum(
                1 for cn in canon_names if bool(fixed_map.get(cn, {}).get("passed", False))
            )
            mars_passed = bool(fixed_map.get("mars", {}).get("passed", False))
            blocked_rejected = (
                "blocked_cavity" in fixed_map
                and not bool(fixed_map["blocked_cavity"]["passed"])
            )
            fixed_summary = {
                "canonical_passed": int(canon_passed),
                "canonical_total": 3,
                "mars_passed": bool(mars_passed),
                "blocked_rejected": bool(blocked_rejected),
                "fixed_all_ok": bool(
                    canon_passed == 3 and mars_passed and blocked_rejected
                ),
                "trials": fixed_map,
            }

        layout_summaries[lname] = {
            "layout": lname,
            "change_rank": int(spp.layout_change_rank(spec_obj)),
            "stage_xy": list(spec_obj.stage_xy),
            "pot": spec_obj.pot,
            "neck_radius_m": spec_obj.neck_radius_m,
            "planter_funnel": bool(spec_obj.planter_funnel),
            "planting_well": bool(spec_obj.planting_well),
            "feasible": bool(feas_map[lname]["feasible"]),
            "feasibility": feas_map[lname],
            "sweep_passed": int(sweep_passed),
            "sweep_total": int(sweep_total),
            "sweep_pass_rate": round(
                float(sweep_passed) / float(max(1, sweep_total)), 4
            ),
            "median_peak_rb_n": med_rb,
            "frac_rb_le_80": frac_rb_le_80,
            "dominant_failures": dict(fail_counts.most_common(5)),
            "fixed_summary": fixed_summary,
            "sweep_trials": sweep_recs,
        }

    return {
        "schema": SWEEP_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_used": False,
        "bioprinted_skin_used": False,
        "seed": int(seed),
        "trials": int(trials),
        "include_fixed": bool(include_fixed),
        "stage2_high_clearance": bool(stage2_high_clearance),
        "teacher_profile": resolved_profile,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "layouts": layout_summaries,
    }


def _print_summary_table(report: dict[str, Any]) -> None:
    if report.get("feasibility_only"):
        print("LAYOUT                        FEAS  DZ_MM   UPRIGHT  ILLEGAL")
        for lname, rec in report["feasibility"].items():
            print(
                f"{lname:28s}  {str(rec['feasible']):5s} {rec['z_err_mm']:6.2f}  "
                f"{rec['upright_cos']:.5f}  {rec['illegal_contacts']}"
            )
        return
    print(
        "LAYOUT                        RK  SWEEP   CANON  MARS  BLK  MED_RB  RB<=80  TOP_FAILURES"
    )
    for lname, rec in report["layouts"].items():
        fs = rec.get("fixed_summary")
        if fs is not None:
            canon_s = f"{fs['canonical_passed']}/{fs['canonical_total']}"
            mars_s = "PASS" if fs["mars_passed"] else "FAIL"
            blk_s = "REJ" if fs["blocked_rejected"] else "LEAK"
        else:
            canon_s, mars_s, blk_s = "-", "-", "-"
        sw_s = f"{rec['sweep_passed']:2d}/{rec['sweep_total']:2d}"
        top_f = ",".join(f"{k}:{v}" for k, v in list(rec["dominant_failures"].items())[:3])
        print(
            f"{lname:28s}  {rec['change_rank']:2d}  {sw_s}  {canon_s:5s}  "
            f"{mars_s:4s}  {blk_s:4s}  {rec['median_peak_rb_n']:6.2f}  "
            f"{rec['frac_rb_le_80']*100:5.1f}%  {top_f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run M34/M35 QP-teacher ergonomic layout sweep for sapling_planting."
    )
    parser.add_argument("--layouts", type=str, default="all")
    parser.add_argument("--seed", type=int, default=35101)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument(
        "--include-fixed",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--hc",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--teacher-profile",
        choices=spp.VALID_SAPLING_TEACHER_PROFILES,
        default=spp.DEFAULT_SAPLING_TEACHER_PROFILE,
    )
    parser.add_argument("--feasibility-only", action="store_true")
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    layout_names = parse_layout_list(args.layouts)
    report = run_sweep(
        layouts=layout_names,
        seed=int(args.seed),
        trials=int(args.trials),
        include_fixed=bool(args.include_fixed),
        stage2_high_clearance=bool(args.hc),
        teacher_profile=str(args.teacher_profile),
        feasibility_only=bool(args.feasibility_only),
        workers=int(args.workers),
    )
    _print_summary_table(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
        print(f"Wrote sweep report: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
