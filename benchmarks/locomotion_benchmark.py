"""Locomotion benchmark harness tracking normative gait on Anthro-01."""

from __future__ import annotations

import math
from typing import Any

from benchmarks.common import (
    DEFAULT_ARCHETYPE,
    DEFAULT_COVERING,
    DEFAULT_GRAVITY_G,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    FRAME_SKIP,
    build_benchmark_result,
    compute_muscle_ctrl_for_qpos_target,
    make_rng,
    prepare_anthro_simulation,
    run_benchmark_cli,
    state_is_finite,
    validate_benchmark_params,
)

BENCHMARK_ID = "locomotion_benchmark"


def run_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    covering: str = DEFAULT_COVERING,
    archetype: str = DEFAULT_ARCHETYPE,
    gravity_g: float = DEFAULT_GRAVITY_G,
    steps: int = DEFAULT_STEPS,
) -> dict[str, Any]:
    """Run closed-loop muscle-actuated gait tracking over ``steps * frame_skip`` substeps."""
    seed, covering, archetype, gravity_g, steps = validate_benchmark_params(
        seed=seed,
        covering=covering,
        archetype=archetype,
        gravity_g=gravity_g,
        steps=steps,
    )

    import mujoco  # lazy optional import
    import numpy as np  # lazy optional import

    from rl.reference_gait import sample_reference_qpos  # lazy import

    sim = prepare_anthro_simulation(
        covering=covering,
        archetype=archetype,
        gravity_g=gravity_g,
    )
    model = sim["model"]
    data = sim["data"]
    rig = sim["rig"]
    cov_spec = sim["covering_spec"]
    arch_spec = sim["archetype_spec"]

    rng = make_rng(seed)
    dt_sub = float(model.opt.timestep)
    dt_ctrl = dt_sub * FRAME_SKIP

    speed_mult = float(cov_spec["speed_mult"]) * float(arch_spec["speed_mult"])
    gait_period_s = 1.2 / max(speed_mult, 0.25)

    # Initialize in phase-0 walk pose with forward heading (-Y) momentum.
    q_init = np.asarray(
        sample_reference_qpos(rig, "walk", 0.0, hand_posture="open"),
        dtype=np.float64,
    )
    data.qpos[:] = q_init
    data.qvel[:] = 0.0
    data.qvel[1] = -0.65 * speed_mult
    # Deterministic small seed-dependent initial micro-perturbation (free of NaNs).
    data.qvel[6:] = rng.normal(0.0, 2e-4, size=model.nv - 6)
    data.act[:] = 0.05
    data.ctrl[:] = 0.05
    mujoco.mj_forward(model, data)

    init_com_xy = data.body("Full Body").subtree_com[:2].copy()
    min_com_z = float(data.body("Full Body").subtree_com[2])
    min_foot_z = min(
        float(data.body(bname).xpos[2])
        for bname in ("calcn_r", "calcn_l", "toes_r", "toes_l")
    )
    max_foot_z = max(
        float(data.body(bname).xpos[2])
        for bname in ("calcn_r", "calcn_l", "toes_r", "toes_l")
    )

    total_work_j = 0.0
    nan_free = state_is_finite(data)
    steps_completed = 0

    for ctrl_idx in range(steps):
        if not nan_free:
            break
        phase = ((ctrl_idx * dt_ctrl) / gait_period_s) % 1.0
        q_ref = np.asarray(
            sample_reference_qpos(rig, "walk", phase, hand_posture="open"),
            dtype=np.float64,
        )
        ctrl_noise = rng.normal(0.0, 1e-4, size=model.nu)

        for _ in range(FRAME_SKIP):
            mujoco.mj_step1(model, data)
            data.ctrl[:] = compute_muscle_ctrl_for_qpos_target(
                model,
                data,
                q_ref,
                kp=125.0,
                kd=8.5,
                baseline_ctrl=0.05,
                gain=0.085,
                ctrl_noise=ctrl_noise,
            )
            mujoco.mj_step2(model, data)

            if not state_is_finite(data):
                nan_free = False
                break

            com_z = float(data.body("Full Body").subtree_com[2])
            min_com_z = min(min_com_z, com_z)
            foot_zs = (
                float(data.body("calcn_r").xpos[2]),
                float(data.body("calcn_l").xpos[2]),
                float(data.body("toes_r").xpos[2]),
                float(data.body("toes_l").xpos[2]),
            )
            min_foot_z = min(min_foot_z, min(foot_zs))
            max_foot_z = max(max_foot_z, max(foot_zs))

            mech_power = float(
                np.sum(np.abs(data.actuator_force * data.actuator_velocity))
            )
            basal_power = 45.0 * float(np.mean(data.act))
            total_work_j += (mech_power + basal_power) * dt_sub

        if nan_free:
            steps_completed += 1

    sim_duration_s = max(steps_completed * dt_ctrl, dt_ctrl)
    final_com_xy = data.body("Full Body").subtree_com[:2].copy()
    distance_m = float(np.linalg.norm(final_com_xy - init_com_xy))
    stride_mps = distance_m / sim_duration_s if nan_free else 0.0

    total_mass_kg = float(model.body("Full Body").subtreemass[0])
    g_eff = max(9.81 * gravity_g, 0.5)
    cost_of_transport = (
        total_work_j / (total_mass_kg * g_eff * max(distance_m, 1e-4))
        if nan_free
        else 0.0
    )
    foot_clearance_m = max(0.0, max_foot_z - min_foot_z) if nan_free else 0.0

    metrics = {
        "stride_mps": round(float(stride_mps), 6),
        "cost_of_transport": round(float(cost_of_transport), 6),
        "com_stability_m": round(float(min_com_z), 6),
        "foot_clearance_m": round(float(foot_clearance_m), 6),
        "steps_completed": int(steps_completed),
        "nan_free": bool(nan_free),
    }

    thresholds = {
        "nan_free": True,
        "steps_completed": int(steps),
        "com_stability_m_gt": 0.35,
        "stride_mps_gt": 0.0,
    }

    passed = bool(
        metrics["nan_free"] is True
        and metrics["steps_completed"] == steps
        and math.isfinite(metrics["com_stability_m"])
        and metrics["com_stability_m"] > 0.35
        and math.isfinite(metrics["stride_mps"])
        and metrics["stride_mps"] > 0.0
    )

    summary = (
        f"Locomotion ({covering}/{archetype}, {gravity_g:.2f}g, {steps} steps): "
        f"stride={metrics['stride_mps']:.3f} m/s, "
        f"min_com_z={metrics['com_stability_m']:.3f} m, "
        f"cot={metrics['cost_of_transport']:.2f}, "
        f"clearance={metrics['foot_clearance_m']:.3f} m"
    )

    return build_benchmark_result(
        benchmark_id=BENCHMARK_ID,
        seed=seed,
        covering=covering,
        archetype=archetype,
        gravity_g=gravity_g,
        steps=steps,
        physics_xml_sha256=sim["physics_xml_sha256"],
        mujoco_version=sim["mujoco_version"],
        passed=passed,
        metrics=metrics,
        thresholds=thresholds,
        summary=summary,
    )


def main(argv: list[str] | None = None) -> int:
    return run_benchmark_cli(
        run_benchmark,
        "Run Anthro-01 MuJoCo locomotion benchmark harness.",
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
