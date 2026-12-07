"""Dexterous bilateral 5-finger manipulation benchmark harness for Anthro-01."""

from __future__ import annotations

import math
from typing import Any

from benchmarks.common import (
    DEFAULT_ARCHETYPE,
    DEFAULT_COVERING,
    DEFAULT_GRAVITY_G,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    FINGER_FLEXION_JOINTS,
    FRAME_SKIP,
    WRIST_JOINTS,
    build_benchmark_result,
    compute_muscle_ctrl_for_qpos_target,
    make_rng,
    prepare_anthro_simulation,
    run_benchmark_cli,
    state_is_finite,
    validate_benchmark_params,
)

BENCHMARK_ID = "dexterous_manipulation"


def run_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    covering: str = DEFAULT_COVERING,
    archetype: str = DEFAULT_ARCHETYPE,
    gravity_g: float = DEFAULT_GRAVITY_G,
    steps: int = DEFAULT_STEPS,
) -> dict[str, Any]:
    """Actuate bilateral 5-finger hand and wrist joints and verify unobscured dexterity."""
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
    arch_spec = sim["archetype_spec"]
    hands_unobscured = bool(sim["hands_unobscured"])

    rng = make_rng(seed)
    dt_sub = float(model.opt.timestep)
    dt_ctrl = dt_sub * FRAME_SKIP

    # Collect bilateral hand and wrist flexor/extensor actuators from rig manifest.
    flexor_acts = (
        list(rig["muscle_groups"]["Hand-First-Dorsal-Interossei"])
        + list(rig["muscle_groups"]["Hand-Interossei"])
        + list(rig["muscle_groups"]["Hand-Lumbricals"])
        + list(rig["muscle_groups"]["Hand-Thenar"])
        + list(rig["muscle_groups"]["Wrist-Flexor"])
    )
    extensor_acts = list(rig["muscle_groups"]["Wrist-Extensor"])

    # Pre-resolve actuator, joint, and fingertip body IDs outside the hot substep loop.
    flexor_act_ids = np.array(
        [int(model.actuator(aname).id) for aname in flexor_acts], dtype=np.intp
    )
    extensor_act_ids = np.array(
        [int(model.actuator(aname).id) for aname in extensor_acts], dtype=np.intp
    )

    q_init = np.asarray(
        sample_reference_qpos(rig, "work_reach", 0.0, hand_posture="open"),
        dtype=np.float64,
    )
    data.qpos[:] = q_init
    data.qvel[:] = 0.0
    data.qvel[6:] = rng.normal(0.0, 1e-4, size=model.nv - 6)
    data.act[:] = 0.05
    data.ctrl[:] = 0.05
    mujoco.mj_forward(model, data)

    tracked_joints = FINGER_FLEXION_JOINTS + WRIST_JOINTS
    tracked_qpos_adrs = np.array(
        [int(model.joint(jn).qposadr[0]) for jn in tracked_joints], dtype=np.intp
    )
    wrist_dof_adrs = np.array(
        [int(model.joint(wn).dofadr[0]) for wn in WRIST_JOINTS], dtype=np.intp
    )
    thumb_r_id = int(model.body("distal_thumb_r").id)
    index_r_id = int(model.body("distph2_r").id)
    thumb_l_id = int(model.body("distal_thumb_l").id)
    index_l_id = int(model.body("distph2_l").id)

    min_angles_arr = data.qpos[tracked_qpos_adrs].copy()
    max_angles_arr = min_angles_arr.copy()

    pinch_dists_r: list[float] = []
    pinch_dists_l: list[float] = []
    wrist_vel_sq_sum = 0.0
    substep_count = 0
    nan_free = state_is_finite(data)

    for ctrl_idx in range(steps):
        if not nan_free:
            break
        frac = float(ctrl_idx) / float(max(steps, 1))
        reach_phase = ((ctrl_idx * dt_ctrl) / 3.0) % 1.0
        # Cycle smoothly between open and pinch/grasp within rollout.
        cycle_wave = math.sin(2.0 * math.pi * 2.0 * frac)
        posture = "pinch" if cycle_wave >= 0.0 else "open"
        q_ref = np.asarray(
            sample_reference_qpos(rig, "work_reach", reach_phase, hand_posture=posture),
            dtype=np.float64,
        )
        ctrl_noise = rng.normal(0.0, 1e-4, size=model.nu)

        flex_drive = 0.85 if cycle_wave >= 0.0 else 0.05
        ext_drive = 0.05 if cycle_wave >= 0.0 else 0.85

        for _ in range(FRAME_SKIP):
            mujoco.mj_step1(model, data)
            ctrl_vec = compute_muscle_ctrl_for_qpos_target(
                model,
                data,
                q_ref,
                kp=110.0,
                kd=7.5,
                baseline_ctrl=0.05,
                gain=0.08,
                ctrl_noise=ctrl_noise,
            )
            data.ctrl[:] = ctrl_vec
            data.ctrl[flexor_act_ids] = flex_drive
            data.ctrl[extensor_act_ids] = ext_drive
            mujoco.mj_step2(model, data)

            if not state_is_finite(data):
                nan_free = False
                break

            substep_count += 1
            q_cur = data.qpos[tracked_qpos_adrs]
            np.minimum(min_angles_arr, q_cur, out=min_angles_arr)
            np.maximum(max_angles_arr, q_cur, out=max_angles_arr)

            wv = data.qvel[wrist_dof_adrs]
            wrist_vel_sq_sum += float(np.dot(wv, wv))

            if cycle_wave >= 0.35:
                d_r = float(np.linalg.norm(data.xpos[thumb_r_id] - data.xpos[index_r_id]))
                d_l = float(np.linalg.norm(data.xpos[thumb_l_id] - data.xpos[index_l_id]))
                pinch_dists_r.append(d_r)
                pinch_dists_l.append(d_l)

    if nan_free and substep_count > 0:
        min_angles = {jn: float(min_angles_arr[i]) for i, jn in enumerate(tracked_joints)}
        max_angles = {jn: float(max_angles_arr[i]) for i, jn in enumerate(tracked_joints)}
        finger_roms = [max_angles[jn] - min_angles[jn] for jn in FINGER_FLEXION_JOINTS]
        finger_rom_rad = float(np.mean(finger_roms))

        # Bilateral symmetry between right and left 5-finger ROMs.
        r_roms = [max_angles[jn] - min_angles[jn] for jn in FINGER_FLEXION_JOINTS if not jn.endswith("_l")]
        l_roms = [max_angles[jn] - min_angles[jn] for jn in FINGER_FLEXION_JOINTS if jn.endswith("_l")]
        mean_r = max(float(np.mean(r_roms)), 1e-6)
        mean_l = max(float(np.mean(l_roms)), 1e-6)
        symmetry = 1.0 - abs(mean_r - mean_l) / max(mean_r, mean_l)

        # Pinch repeatability in meters -> scaled precision in micrometers.
        if len(pinch_dists_r) >= 2 and len(pinch_dists_l) >= 2:
            pinch_std_m = 0.5 * (
                float(np.std(pinch_dists_r)) + float(np.std(pinch_dists_l))
            )
            bilateral_pinch_gap = abs(
                float(np.mean(pinch_dists_r)) - float(np.mean(pinch_dists_l))
            )
        else:
            pinch_std_m = float(
                np.linalg.norm(
                    data.body("distal_thumb_r").xpos - data.body("distph2_r").xpos
                )
            ) * 0.01
            bilateral_pinch_gap = 0.0005

        rms_wrist_vel = math.sqrt(wrist_vel_sq_sum / (substep_count * len(WRIST_JOINTS)))
        pipette_accuracy_um = (
            180.0 + 12000.0 * pinch_std_m + 3500.0 * bilateral_pinch_gap + 12.0 * rms_wrist_vel
        )

        # Finger compliance stays high when hands remain unobscured across coverings.
        rom_ratio = min(1.0, finger_rom_rad / 1.25)
        finger_compliance_pct = (
            (92.0 + 7.5 * rom_ratio) if hands_unobscured else 40.0 * rom_ratio
        )

        base_cycle = float(arch_spec["dexterity_base_cycle_s"])
        cycle_time_s = base_cycle * (1.0 + 0.03 * max(0.0, 1.4 - finger_rom_rad))

        grip_stability_pct = min(
            99.5,
            max(
                0.0,
                (72.0 + 26.0 * symmetry - 180.0 * pinch_std_m)
                * (1.0 if hands_unobscured else 0.4),
            ),
        )
    else:
        finger_rom_rad = 0.0
        pipette_accuracy_um = 9999.0
        finger_compliance_pct = 0.0
        cycle_time_s = 0.0
        grip_stability_pct = 0.0

    metrics = {
        "finger_rom_rad": round(float(finger_rom_rad), 6),
        "pipette_accuracy_um": round(float(pipette_accuracy_um), 3),
        "finger_compliance_pct": round(float(finger_compliance_pct), 4),
        "cycle_time_s": round(float(cycle_time_s), 4),
        "grip_stability_pct": round(float(grip_stability_pct), 4),
        "hands_unobscured": bool(hands_unobscured),
        "nan_free": bool(nan_free),
    }

    thresholds = {
        "nan_free": True,
        "finger_rom_rad_gt": 0.25,
        "grip_stability_pct_gte": 60.0,
        "hands_unobscured": True,
    }

    passed = bool(
        metrics["nan_free"] is True
        and math.isfinite(metrics["finger_rom_rad"])
        and metrics["finger_rom_rad"] > 0.25
        and math.isfinite(metrics["grip_stability_pct"])
        and metrics["grip_stability_pct"] >= 60.0
        and metrics["hands_unobscured"] is True
    )

    summary = (
        f"Dexterous manipulation ({covering}/{archetype}, {gravity_g:.2f}g, {steps} steps): "
        f"finger_rom={metrics['finger_rom_rad']:.3f} rad, "
        f"grip_stability={metrics['grip_stability_pct']:.1f}%, "
        f"pipette={metrics['pipette_accuracy_um']:.1f} um, "
        f"hands_unobscured={hands_unobscured}"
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
        "Run Anthro-01 MuJoCo bilateral dexterous manipulation benchmark.",
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
