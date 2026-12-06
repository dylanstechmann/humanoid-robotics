"""Vascularized bioprinted skin flexion and perfusion benchmark for Anthro-01."""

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

BENCHMARK_ID = "vascular_skin_flex"

# Joints spanning the 6 vascularized dermal regions (thoracic, neck_carotid,
# brachial, radial, femoral, tibial) defined in robots/anthro-01/coverings.json.
DERMAL_FLEX_JOINTS: tuple[str, ...] = (
    "flex_extension",
    "shoulder_elv_r",
    "shoulder_elv_l",
    "elbow_flexion_r",
    "elbow_flexion_l",
    "hip_flexion_r",
    "hip_flexion_l",
    "knee_angle_r",
    "knee_angle_l",
)


def run_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    covering: str = DEFAULT_COVERING,
    archetype: str = DEFAULT_ARCHETYPE,
    gravity_g: float = DEFAULT_GRAVITY_G,
    steps: int = DEFAULT_STEPS,
) -> dict[str, Any]:
    """Evaluate dermal strain, perfusion retention, and follicle retention over joint flexion."""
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

    rng = make_rng(seed)
    dt_sub = float(model.opt.timestep)
    dt_ctrl = dt_sub * FRAME_SKIP

    q_init = np.asarray(
        sample_reference_qpos(rig, "walk", 0.0, hand_posture="open"),
        dtype=np.float64,
    )
    data.qpos[:] = q_init
    data.qvel[:] = 0.0
    data.qvel[6:] = rng.normal(0.0, 1e-4, size=model.nv - 6)
    data.act[:] = 0.05
    data.ctrl[:] = 0.05
    mujoco.mj_forward(model, data)

    min_q = {jn: float(data.joint(jn).qpos[0]) for jn in DERMAL_FLEX_JOINTS}
    max_q = dict(min_q)
    nan_free = state_is_finite(data)

    for ctrl_idx in range(steps):
        if not nan_free:
            break
        phase = ((ctrl_idx * dt_ctrl) / 1.2) % 1.0
        clip = "walk" if (ctrl_idx % 2 == 0) else "work_reach"
        q_ref = np.asarray(
            sample_reference_qpos(rig, clip, phase, hand_posture="open"),
            dtype=np.float64,
        )
        ctrl_noise = rng.normal(0.0, 1e-4, size=model.nu)

        for _ in range(FRAME_SKIP):
            mujoco.mj_step1(model, data)
            data.ctrl[:] = compute_muscle_ctrl_for_qpos_target(
                model,
                data,
                q_ref,
                kp=120.0,
                kd=8.0,
                baseline_ctrl=0.05,
                gain=0.085,
                ctrl_noise=ctrl_noise,
            )
            mujoco.mj_step2(model, data)

            if not state_is_finite(data):
                nan_free = False
                break

            for jn in DERMAL_FLEX_JOINTS:
                val = float(data.joint(jn).qpos[0])
                if val < min_q[jn]:
                    min_q[jn] = val
                if val > max_q[jn]:
                    max_q[jn] = val

    wearing_bioprinted_skin = covering == "bioprinted_skin"

    if nan_free and wearing_bioprinted_skin:
        excursions = [max_q[jn] - min_q[jn] for jn in DERMAL_FLEX_JOINTS]
        mean_exc_rad = float(np.mean(excursions))
        max_exc_rad = float(np.max(excursions))
        flex_ratio = float(cov_spec["flex_stiffness_ratio"])

        # Dermal strain over vascularized envelope proportional to joint excursion & compliance.
        dermal_strain_pct = min(
            42.0,
            max(4.0, (12.0 * mean_exc_rad + 7.5 * max_exc_rad) * flex_ratio),
        )

        vi = cov_spec["vascular_interface"]
        defaults = vi["skin_metrics_defaults"]
        bounds = vi["skin_metrics_bounds"]
        nominal_perfusion = float(defaults["vascular_perfusion_pct"])
        min_perf_bound = float(bounds["vascular_perfusion_pct"][0])
        nominal_viability = float(defaults["cell_viability_pct"])
        nominal_follicles = float(defaults["hair_follicle_density_per_cm2"])
        follicle_lo, follicle_hi = (
            float(bounds["hair_follicle_density_per_cm2"][0]),
            float(bounds["hair_follicle_density_per_cm2"][1]),
        )

        # Mild reversible perfusion attenuation under cyclic dermal strain.
        perfusion_retention_pct = max(
            min_perf_bound,
            min(
                100.0,
                nominal_perfusion - 0.14 * dermal_strain_pct - 0.25 * max(0.0, gravity_g - 1.0),
            ),
        )
        follicle_density_post = max(
            follicle_lo,
            min(follicle_hi, nominal_follicles * (1.0 - 0.0012 * dermal_strain_pct)),
        )
        follicle_retention_pct = min(
            100.0,
            (follicle_density_post / nominal_follicles) * (0.98 + 0.02 * (nominal_viability / 100.0)) * 100.0,
        )
    else:
        # Non-bioprinted coverings emit clean 0% biological readings.
        perfusion_retention_pct = 0.0
        follicle_retention_pct = 0.0
        dermal_strain_pct = 0.0

    metrics = {
        "perfusion_retention_pct": round(float(perfusion_retention_pct), 4),
        "follicle_retention_pct": round(float(follicle_retention_pct), 4),
        "dermal_strain_pct": round(float(dermal_strain_pct), 4),
        "wearing_bioprinted_skin": bool(wearing_bioprinted_skin),
        "nan_free": bool(nan_free),
    }

    if wearing_bioprinted_skin:
        thresholds = {
            "nan_free": True,
            "wearing_bioprinted_skin": True,
            "perfusion_retention_pct_gte": 50.0,
            "dermal_strain_pct_lte": 45.0,
        }
        passed = bool(
            metrics["nan_free"] is True
            and metrics["wearing_bioprinted_skin"] is True
            and math.isfinite(metrics["perfusion_retention_pct"])
            and metrics["perfusion_retention_pct"] >= 50.0
            and math.isfinite(metrics["dermal_strain_pct"])
            and metrics["dermal_strain_pct"] <= 45.0
        )
    else:
        thresholds = {
            "nan_free": True,
            "wearing_bioprinted_skin": False,
            "perfusion_retention_pct_eq": 0.0,
        }
        passed = bool(
            metrics["nan_free"] is True
            and metrics["wearing_bioprinted_skin"] is False
            and metrics["perfusion_retention_pct"] == 0.0
        )

    summary = (
        f"Vascular skin flex ({covering}/{archetype}, {gravity_g:.2f}g, {steps} steps): "
        f"bioprinted={wearing_bioprinted_skin}, "
        f"perfusion={metrics['perfusion_retention_pct']:.2f}%, "
        f"follicles={metrics['follicle_retention_pct']:.2f}%, "
        f"strain={metrics['dermal_strain_pct']:.2f}%"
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
        "Run Anthro-01 MuJoCo vascular skin flex benchmark.",
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
