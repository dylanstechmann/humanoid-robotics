"""Sustained high-load thermal and wear stress benchmark harness for Anthro-01."""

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

BENCHMARK_ID = "thermal_wear_stress"

AMBIENT_TEMP_C = 22.0
THROTTLE_TEMP_C = 90.0
THERMAL_CAPACITY_J_PER_C = 140.0
BASE_COOLING_W_PER_C = 14.0


def run_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    covering: str = DEFAULT_COVERING,
    archetype: str = DEFAULT_ARCHETYPE,
    gravity_g: float = DEFAULT_GRAVITY_G,
    steps: int = DEFAULT_STEPS,
) -> dict[str, Any]:
    """Run sustained high-load actuator profile under gravity and covering thermal/wear terms."""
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

    therm_diss_mult = float(cov_spec["thermal_dissipation_mult"])
    wear_mult = float(cov_spec["wear_mult"])
    heat_delta_c = float(cov_spec["heat_delta_c"])
    if covering == "bioprinted_skin":
        heat_delta_c += float(
            cov_spec["vascular_interface"]["anagen_hair"]["thermal_insulation_delta_c"]
        )

    heat_factor = float(arch_spec["heat_factor"])
    payload_kg = float(arch_spec["payload_class_kg"])
    load_scale = 1.0 + 0.012 * payload_kg

    # Apply archetype rated payload stress cleanly onto torso during stress test.
    old_torso_m = float(model.body("torso").mass[0])
    extra_load_m = 0.25 * payload_kg
    if old_torso_m > 0.0 and extra_load_m > 0.0:
        new_torso_m = old_torso_m + extra_load_m
        model.body("torso").mass[0] = new_torso_m
        model.body("torso").inertia[:] = model.body("torso").inertia * (
            new_torso_m / old_torso_m
        )
        mujoco.mj_setConst(model, data)

    q_init = np.asarray(
        sample_reference_qpos(rig, "work_reach", 0.0, hand_posture="power_grasp"),
        dtype=np.float64,
    )
    data.qpos[:] = q_init
    data.qvel[:] = 0.0
    data.qvel[6:] = rng.normal(0.0, 1e-4, size=model.nv - 6)
    data.act[:] = 0.25
    data.ctrl[:] = 0.25
    mujoco.mj_forward(model, data)

    temp_c = AMBIENT_TEMP_C + max(0.0, heat_delta_c)
    peak_temp_c = temp_c
    delta_wear_pct = 0.0
    power_sum_w = 0.0
    substeps = 0
    nan_free = state_is_finite(data)

    for ctrl_idx in range(steps):
        if not nan_free:
            break
        phase = ((ctrl_idx * dt_ctrl) / 1.5) % 1.0
        q_ref = np.asarray(
            sample_reference_qpos(rig, "work_reach", phase, hand_posture="power_grasp"),
            dtype=np.float64,
        )
        ctrl_noise = rng.normal(0.0, 2e-4, size=model.nu)

        for _ in range(FRAME_SKIP):
            mujoco.mj_step1(model, data)
            # High-duty tracking + tonic co-contraction floor (0.28) to stress actuators.
            ctrl_vec = compute_muscle_ctrl_for_qpos_target(
                model,
                data,
                q_ref,
                kp=150.0,
                kd=9.0,
                baseline_ctrl=0.28,
                gain=0.10,
                ctrl_noise=ctrl_noise,
            )
            data.ctrl[:] = ctrl_vec
            mujoco.mj_step2(model, data)

            if not state_is_finite(data):
                nan_free = False
                break

            substeps += 1
            mech_power_w = float(
                np.sum(np.abs(data.actuator_force * data.actuator_velocity))
            )
            # Isometric actuator resistive dissipation scales with sum(F^2) and activation.
            iso_heat_w = 0.00018 * float(np.sum(data.actuator_force * data.actuator_force))
            inst_power_w = (mech_power_w + iso_heat_w) * heat_factor * load_scale
            power_sum_w += inst_power_w

            # Thermal RC integration over dt_sub.
            cooling_w = BASE_COOLING_W_PER_C * therm_diss_mult * (
                temp_c - (AMBIENT_TEMP_C + heat_delta_c)
            )
            # Amplify thermal stress response per simulated second for 1s stress sweep.
            dtemp = ((0.065 * inst_power_w) - cooling_w) / THERMAL_CAPACITY_J_PER_C
            temp_c = max(AMBIENT_TEMP_C - 5.0, temp_c + dtemp * dt_sub * 10.0)
            if temp_c > peak_temp_c:
                peak_temp_c = temp_c

            # Cumulative mechanical wear increment scaled by covering wear_mult.
            wear_rate_per_s = 0.00012 * (inst_power_w / 100.0) * wear_mult
            delta_wear_pct += wear_rate_per_s * dt_sub

    mean_power_w = (power_sum_w / substeps) if (nan_free and substeps > 0) else 0.0
    thermal_margin_c = THROTTLE_TEMP_C - peak_temp_c
    throttled = bool(peak_temp_c >= THROTTLE_TEMP_C)

    metrics = {
        "peak_actuator_temp_c": round(float(peak_temp_c), 4),
        "delta_wear_pct": round(float(delta_wear_pct), 6),
        "thermal_margin_c": round(float(thermal_margin_c), 4),
        "throttled": bool(throttled),
        "mean_actuator_power_w": round(float(mean_power_w), 4),
        "nan_free": bool(nan_free),
    }

    thresholds = {
        "nan_free": True,
        "peak_actuator_temp_c_lt": 125.0,
        "delta_wear_pct_gte": 0.0,
    }

    passed = bool(
        metrics["nan_free"] is True
        and math.isfinite(metrics["peak_actuator_temp_c"])
        and metrics["peak_actuator_temp_c"] < 125.0
        and math.isfinite(metrics["delta_wear_pct"])
        and metrics["delta_wear_pct"] >= 0.0
    )

    summary = (
        f"Thermal/wear stress ({covering}/{archetype}, {gravity_g:.2f}g, {steps} steps): "
        f"peak_temp={metrics['peak_actuator_temp_c']:.2f} C, "
        f"margin={metrics['thermal_margin_c']:.2f} C, "
        f"delta_wear={metrics['delta_wear_pct']:.5f}%, "
        f"mean_power={metrics['mean_actuator_power_w']:.1f} W"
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
        "Run Anthro-01 MuJoCo thermal and wear stress benchmark.",
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
