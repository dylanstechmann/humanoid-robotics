#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Non-biological physical coverings (metal/plastic/rubber) & Earth/Mars/Moon gravity suite (Milestone 20 Track E).

Evaluates Anthro-01 floating-base unwelded balance, push recovery, bipedal stepping, and
manipulation across Earth (1.000 g), Mars (0.378 g), and Moon (0.165 g) gravities and
four non-biological physical covering overlays (``none``, ``printed_polymer``,
``printed_metal``, and additive simulation-only ``elastomer_rubber``) while keeping
``robots/anthro-01/coverings.json`` and ``robots/anthro-01/model/*`` completely untouched,
preserving ``hands_unobscured: true`` at the wrist cuffs (``ulna_r``/``ulna_l``), and
explicitly deferring ``bioprinted_skin`` pending ``bioprinting-workbench`` progress.

Sets explicit ``geom_priority = 1`` on foot collision geoms so MuJoCo's equal-priority
``max(geom1, geom2)`` friction rule does not silently mask lower-friction shells
(``printed_metal``, ``printed_polymer``) behind canonical ``floor`` friction (``1.0``).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.reference_gait import DEFAULT_RIG_MANIFEST_PATH, load_rig_manifest  # noqa: E402
from tools.anthro import (  # noqa: E402
    bipedal_step_qp as bsq,
    compose_anthro_scene,
    stand_balance_qp as sbq,
    unwelded_manipulation_qp as umq,
    workbench_reach_qp as wqp,
)

ENV_COVERING_SUITE_SCHEMA = "humanoid-robotics/unwelded-env-covering-suite/1"
ENV_COVERING_BALANCE_SCHEMA = "humanoid-robotics/unwelded-env-covering-balance/1"

DEFERRED_COVERINGS: dict[str, str] = {
    "bioprinted_skin": "deferred_pending_bioprinting_workbench",
}

GRAVITY_REGIMES: dict[str, float] = {
    "earth": 1.000,
    "mars": 0.378,
    "moon": 0.165,
}

# Non-biological physical covering overlays. printed_polymer and printed_metal match
# robots/anthro-01/coverings.json mass and flex_stiffness_ratio; elastomer_rubber is an
# additive simulation-only TPU/rubber shell + non-marking high-grip sole overlay.
NON_BIO_COVERING_PROFILES: dict[str, dict[str, Any]] = {
    "none": {
        "material_class": "exposed_endoskeleton",
        "source": "coverings.json",
        "added_mass_kg": 0.0,
        "flex_stiffness_ratio": 1.00,
        "sole_friction": 1.00,
        "sole_solref": (0.020, 1.0),
        "hands_unobscured": True,
    },
    "printed_polymer": {
        "material_class": "plastic_polymer",
        "source": "coverings.json",
        "added_mass_kg": 3.2,
        "flex_stiffness_ratio": 1.08,
        "sole_friction": 0.65,
        "sole_solref": (0.020, 1.0),
        "hands_unobscured": True,
    },
    "printed_metal": {
        "material_class": "cnc_metal",
        "source": "coverings.json",
        "added_mass_kg": 7.4,
        "flex_stiffness_ratio": 1.15,
        "sole_friction": 0.45,
        "sole_solref": (0.017, 1.0),
        "hands_unobscured": True,
    },
    "elastomer_rubber": {
        "material_class": "compliant_rubber_elastomer",
        "source": "m20_additive_simulation_overlay",
        "added_mass_kg": 4.2,
        "flex_stiffness_ratio": 1.06,
        "sole_friction": 1.25,
        "sole_solref": (0.021, 1.2),
        "hands_unobscured": True,
    },
}

NON_BIO_COVERINGS: tuple[str, ...] = tuple(NON_BIO_COVERING_PROFILES.keys())

_HAND_BODY_TOKENS: tuple[str, ...] = (
    "lunate_",
    "scaphoid_",
    "pisiform_",
    "triquetrum_",
    "hamate_",
    "capitate_",
    "trapezoid_",
    "trapezium_",
    "firstmc_",
    "secondmc_",
    "thirdmc_",
    "fourthmc_",
    "fifthmc_",
    "proximal_thumb_",
    "distal_thumb_",
    "2proxph_",
    "3proxph_",
    "4proxph_",
    "5proxph_",
    "midph",
    "distph",
)

_FOOT_BODIES: frozenset[str] = frozenset(("calcn_r", "toes_r", "calcn_l", "toes_l"))


def _is_hand_body_name(name: str) -> bool:
    return any(tok in name for tok in _HAND_BODY_TOKENS)


def apply_non_bio_covering_and_gravity(
    model: mujoco.MjModel,
    *,
    covering: str = "none",
    gravity_g: float = 1.0,
    sole_friction_override: float | None = None,
) -> dict[str, Any]:
    """Apply physical non-biological covering mass/damping/sole friction and gravity in place.

    Strictly preserves bilateral 5-finger hands and wrists unobscured (mass, damping, and
    tendons unchanged within ``1e-12``) and sets ``geom_priority = 1`` on foot collision
    geoms so lower-friction shells are never silently overridden by floor ``friction=1.0``.
    """
    if covering in DEFERRED_COVERINGS:
        raise ValueError(
            f"Covering {covering!r} is explicitly deferred ({DEFERRED_COVERINGS[covering]})"
        )
    if covering not in NON_BIO_COVERING_PROFILES:
        raise ValueError(
            f"Unsupported non-biological covering {covering!r}; expected one of {NON_BIO_COVERINGS!r}"
        )
    if not math.isfinite(gravity_g) or float(gravity_g) <= 0.0:
        raise ValueError("gravity_g must be positive and finite")

    prof = NON_BIO_COVERING_PROFILES[covering]
    rig = load_rig_manifest(DEFAULT_RIG_MANIFEST_PATH)
    hand_joint_names = {
        str(j["name"])
        for j in rig["joints"]
        if str(j.get("group", "")) in ("hand_l", "hand_r", "wrist_l", "wrist_r")
    }

    n_anthro_bodies = min(104, int(model.nbody))
    hand_body_ids: list[int] = []
    envelope_body_ids: list[int] = []
    for bid in range(1, n_anthro_bodies):
        bname = str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), bid) or "")
        if _is_hand_body_name(bname):
            hand_body_ids.append(bid)
        elif float(model.body_mass[bid]) > 0.0:
            envelope_body_ids.append(bid)

    hand_dof_adrs: list[int] = []
    non_hand_dof_adrs: list[int] = []
    for jid in range(int(model.njnt)):
        jname = str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_JOINT), jid) or "")
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        b_id = int(model.jnt_bodyid[jid])
        if b_id >= n_anthro_bodies:
            continue
        dadr = int(model.jnt_dofadr[jid])
        bname = str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), b_id) or "")
        if jname in hand_joint_names or _is_hand_body_name(bname):
            hand_dof_adrs.append(dadr)
        else:
            non_hand_dof_adrs.append(dadr)

    hand_mass_before = model.body_mass[hand_body_ids].copy()
    hand_damp_before = model.dof_damping[hand_dof_adrs].copy()
    ten_stiff_before = model.tendon_stiffness.copy()
    ten_damp_before = model.tendon_damping.copy()

    # Set planetary gravity.
    model.opt.gravity[0] = 0.0
    model.opt.gravity[1] = 0.0
    model.opt.gravity[2] = -9.81 * float(gravity_g)

    # Distribute added covering mass across proximal envelope bodies only (hands untouched).
    added_mass = float(prof["added_mass_kg"])
    if added_mass > 0.0 and envelope_body_ids:
        env_idx = np.asarray(envelope_body_ids, dtype=np.int32)
        base_m = model.body_mass[env_idx].copy()
        tot_env = float(np.sum(base_m))
        if tot_env > 0.0:
            new_m = base_m + added_mass * (base_m / tot_env)
            scales = new_m / base_m
            model.body_mass[env_idx] = new_m
            model.body_inertia[env_idx] = model.body_inertia[env_idx] * scales[:, None]

    # Scale non-hand joint damping by covering flex_stiffness_ratio.
    flex_ratio = float(prof["flex_stiffness_ratio"])
    if non_hand_dof_adrs and abs(flex_ratio - 1.0) > 1e-12:
        nh_idx = np.asarray(non_hand_dof_adrs, dtype=np.int32)
        model.dof_damping[nh_idx] = model.dof_damping[nh_idx] * flex_ratio

    # Set foot sole friction & compliance with explicit geom_priority = 1 so MuJoCo
    # does not mask lower-friction shells behind floor friction (1.0, priority=0).
    # Preserve floor torsional/rolling friction scaling and align geom_margin=0.0 with
    # floor so MuJoCo's dist<0 foot touch sensors remain active under stiffer soles and
    # reduced lunar/Martian normal weight.
    floor_gid = mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "floor")
    floor_torsion = float(model.geom_friction[floor_gid, 1]) if floor_gid >= 0 else 0.1
    floor_rolling = float(model.geom_friction[floor_gid, 2]) if floor_gid >= 0 else 0.1
    sole_mu = (
        float(prof["sole_friction"])
        if sole_friction_override is None
        else float(sole_friction_override)
    )
    sole_solref = tuple(float(x) for x in prof["sole_solref"])
    foot_geom_count = 0
    for gid in range(int(model.ngeom)):
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        bid = int(model.geom_bodyid[gid])
        bname = str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), bid) or "")
        if bname in _FOOT_BODIES:
            model.geom_friction[gid, 0] = sole_mu
            model.geom_friction[gid, 1] = max(
                float(model.geom_friction[gid, 1]),
                floor_torsion * min(1.0, sole_mu),
            )
            model.geom_friction[gid, 2] = max(
                float(model.geom_friction[gid, 2]),
                floor_rolling * min(1.0, sole_mu),
            )
            model.geom_solref[gid, 0] = sole_solref[0]
            model.geom_solref[gid, 1] = sole_solref[1]
            model.geom_margin[gid] = 0.0
            model.geom_priority[gid] = 1
            foot_geom_count += 1

    data_tmp = mujoco.MjData(model)
    mujoco.mj_setConst(model, data_tmp)

    hands_unobscured = bool(
        np.all(np.abs(model.body_mass[hand_body_ids] - hand_mass_before) <= 1e-12)
        and np.all(np.abs(model.dof_damping[hand_dof_adrs] - hand_damp_before) <= 1e-12)
        and np.all(np.abs(model.tendon_stiffness - ten_stiff_before) <= 1e-12)
        and np.all(np.abs(model.tendon_damping - ten_damp_before) <= 1e-12)
    )
    if not hands_unobscured:
        raise RuntimeError(
            f"Covering {covering!r} violated hands_unobscured invariant on Anthro-01 hands"
        )

    return {
        "covering": str(covering),
        "material_class": str(prof["material_class"]),
        "source": str(prof["source"]),
        "added_mass_kg": round(added_mass, 4),
        "total_robot_mass_kg": round(float(np.sum(model.body_mass[:n_anthro_bodies])), 4),
        "flex_stiffness_ratio": round(flex_ratio, 4),
        "sole_friction": round(sole_mu, 4),
        "sole_solref": [round(sole_solref[0], 4), round(sole_solref[1], 4)],
        "sole_priority": 1,
        "foot_collision_geoms_updated": int(foot_geom_count),
        "gravity_g": round(float(gravity_g), 4),
        "gravity_mps2": round(float(abs(model.opt.gravity[2])), 5),
        "hands_unobscured": True,
    }


def _visual_covering_for_overlay(covering: str) -> str:
    if covering in compose_anthro_scene.COVERING_MODES:
        return covering
    return "printed_polymer"


def run_env_covering_balance_trial(
    *,
    covering: str = "none",
    gravity_g: float = 1.0,
    duration_s: float = 5.0,
    push_force_n: tuple[float, float, float] | None = None,
    push_start_s: float = 2.0,
    push_duration_s: float = 0.15,
    sole_friction_override: float | None = None,
    trial_name: str | None = None,
) -> dict[str, Any]:
    """Run unwelded 416-muscle standing + gravity-scaled push recovery for covering x gravity."""
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering=_visual_covering_for_overlay(covering),
        include_workbench=False,
        include_tote=False,
        include_prop=False,
        dynamic_props=False,
        pelvis_weld_stand=False,
    )
    model = spec.compile()
    overlay_meta = apply_non_bio_covering_and_gravity(
        model,
        covering=covering,
        gravity_g=gravity_g,
        sole_friction_override=sole_friction_override,
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    g_ratio = float(gravity_g)
    sole_mu = float(overlay_meta["sole_friction"])
    # Default push scales linearly with planetary weight (~50 N * g_ratio x 0.15 s).
    if push_force_n is None:
        push_vec = np.array([50.0 * g_ratio, 0.0, 0.0], dtype=np.float64)
    else:
        push_vec = np.asarray(push_force_n, dtype=np.float64)

    topology = wqp.build_coupling_topology()
    ctrl_mu = min(0.70, max(0.04, 0.85 * sole_mu))
    controller = sbq.UnweldedStandBalanceController(
        model,
        topology,
        data_ref=data,
        gravity_scale_gains=(abs(g_ratio - 1.0) > 1e-6),
        friction_coeff=ctrl_mu,
    )
    controller.reset(0.05, float(data.time))

    dt_s = float(model.opt.timestep)
    frame_skip = 5
    n_steps = int(round(float(duration_s) / (dt_s * frame_skip)))
    full_body_id = int(model.body("Full Body").id)
    pelvis_id = int(model.body("pelvis").id)
    torso_id = int(model.body("torso").id)
    calcn_r_id = int(model.body("calcn_r").id)
    calcn_l_id = int(model.body("calcn_l").id)
    r_foot_bodies = {calcn_r_id, int(model.body("toes_r").id)}
    l_foot_bodies = {calcn_l_id, int(model.body("toes_l").id)}
    fbuf = np.zeros(6, dtype=np.float64)

    foot_r0 = data.body(calcn_r_id).xpos[:2].copy()
    foot_l0 = data.body(calcn_l_id).xpos[:2].copy()

    has_push = bool(float(wqp._det_norm(push_vec)) > 0.0 and float(push_duration_s) > 0.0)
    push_start_sub = int(round(float(push_start_s) / dt_s)) if has_push else 0
    push_dur_sub = max(1, int(round(float(push_duration_s) / dt_s))) if has_push else 0
    push_end_sub = push_start_sub + push_dur_sub

    min_com_z = math.inf
    max_tilt = 0.0
    max_foot_slip_mm = 0.0
    bilat_steps = 0
    nan_free = True
    actual_substeps = 0
    min_foot_con = max(5.0, 20.0 * g_ratio)

    for _ in range(n_steps):
        u, _ = controller.compute_ctrl(model, data)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        aborted = False
        for _ in range(frame_skip):
            data.xfrc_applied[:] = 0.0
            if has_push and push_start_sub <= actual_substeps < push_end_sub:
                data.xfrc_applied[torso_id, :3] = push_vec
            mujoco.mj_step(model, data)
            actual_substeps += 1
            if not wqp.pick_place_state_is_finite(data):
                nan_free = False
                aborted = True
                break
        data.xfrc_applied[:] = 0.0
        if aborted:
            break

        mujoco.mj_subtreeVel(model, data)
        com_z = float(data.body(full_body_id).subtree_com[2])
        tilt_deg = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        r_con, l_con, con_fin = sbq.compute_foot_floor_contact_forces(
            model,
            data,
            right_foot_bodies=r_foot_bodies,
            left_foot_bodies=l_foot_bodies,
            force_buf=fbuf,
        )
        if not (math.isfinite(com_z) and math.isfinite(tilt_deg) and con_fin):
            nan_free = False
            break
        min_com_z = min(min_com_z, com_z)
        max_tilt = max(max_tilt, tilt_deg)
        if r_con >= min_foot_con and l_con >= min_foot_con:
            bilat_steps += 1
        slip_r = float(wqp._det_norm(data.body(calcn_r_id).xpos[:2] - foot_r0)) * 1000.0
        slip_l = float(wqp._det_norm(data.body(calcn_l_id).xpos[:2] - foot_l0)) * 1000.0
        max_foot_slip_mm = max(max_foot_slip_mm, slip_r, slip_l)

    bilat_ratio = float(bilat_steps) / float(max(1, n_steps))
    if nan_free:
        mujoco.mj_subtreeVel(model, data)
        end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        end_com_speed = float(wqp._det_norm(data.subtree_linvel[full_body_id]))
    else:
        end_tilt = None
        end_com_speed = None

    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if not math.isfinite(min_com_z) or min_com_z < 0.78:
        failure_reasons.append("com_z_below_collapse_threshold")
    if not math.isfinite(max_tilt) or max_tilt > 15.0:
        failure_reasons.append("pelvis_tilt_above_threshold")
    if end_tilt is None or end_tilt > 12.0:
        failure_reasons.append("end_pelvis_tilt_above_threshold")
    if bilat_ratio < 0.90:
        failure_reasons.append("bilateral_support_below_threshold")
    if end_com_speed is None or end_com_speed > 0.20:
        failure_reasons.append("end_com_speed_above_threshold")
    if max_foot_slip_mm > 60.0:
        failure_reasons.append("foot_slip_above_threshold")

    passed = bool(nan_free and not failure_reasons)
    return {
        "schema": ENV_COVERING_BALANCE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "trial_name": trial_name or f"balance_{covering}_g{gravity_g:.3f}",
        "passed": passed,
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "nan_free": bool(nan_free),
        "overlay": overlay_meta,
        "push_force_n": [round(float(x), 3) for x in push_vec],
        "summary": {
            "min_com_z_m": wqp._nullable_float(min_com_z, 5) if math.isfinite(min_com_z) else None,
            "max_pelvis_tilt_deg": wqp._nullable_float(max_tilt, 4),
            "end_pelvis_tilt_deg": wqp._nullable_float(end_tilt, 4) if end_tilt is not None else None,
            "bilateral_support_ratio": round(bilat_ratio, 4),
            "end_com_speed_mps": wqp._nullable_float(end_com_speed, 5) if end_com_speed is not None else None,
            "max_foot_slip_mm": round(max_foot_slip_mm, 3),
        },
    }


def run_env_covering_step_trial(
    *,
    covering: str = "none",
    gravity_g: float = 1.0,
    num_steps: int = 4,
    stride_scale: float = 0.70,
    recover_steps: int = 200,
    sole_friction_override: float | None = None,
    trial_name: str | None = None,
) -> dict[str, Any]:
    """Run gravity-scaled unwelded 416-muscle bipedal stepping for covering x gravity."""
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering=_visual_covering_for_overlay(covering),
        include_workbench=False,
        include_tote=False,
        include_prop=False,
        dynamic_props=False,
        pelvis_weld_stand=False,
    )
    model = spec.compile()
    overlay_meta = apply_non_bio_covering_and_gravity(
        model,
        covering=covering,
        gravity_g=gravity_g,
        sole_friction_override=sole_friction_override,
    )
    sole_mu = float(overlay_meta["sole_friction"])
    ctrl_mu = min(0.70, max(0.05, 0.85 * sole_mu))
    # Scale weight-transfer and swing phase durations for reduced sole friction
    # (lower lateral shear cone F_xy <= mu * F_z) and reduced planetary gravity.
    g_val = float(gravity_g)
    mu_shift_scale = min(1.30, max(1.0, 0.55 / max(0.25, ctrl_mu)))
    if g_val < 0.25:
        first_shift = int(round(125 * mu_shift_scale))
        transfer_shift = int(round(135 * mu_shift_scale))
        swing_st = 60
        eff_recover = int(recover_steps)
    elif g_val < 0.50:
        first_shift = int(round(120 * mu_shift_scale))
        transfer_shift = int(round(155 * mu_shift_scale))
        swing_st = 50
        eff_recover = int(recover_steps)
    else:
        first_shift = int(round(100 * mu_shift_scale))
        transfer_shift = int(round(120 * mu_shift_scale))
        swing_st = 50
        eff_recover = int(recover_steps)
    rep = bsq.run_locomotion_v2_harness(
        num_steps=num_steps,
        stride_scale=stride_scale,
        recover_steps=eff_recover,
        target_yaw_deg=0.0,
        gravity_g=gravity_g,
        gravity_scale_gains=True,
        friction_coeff=ctrl_mu,
        model_override=model,
        scene_covering=covering,
        trial_name=trial_name or f"step_{covering}_g{gravity_g:.3f}",
        min_end_stance_width_mm=110.0,
        min_recover_stance_width_mm=105.0,
        first_shift_steps=first_shift,
        transfer_shift_steps=transfer_shift,
        swing_steps=swing_st,
    )
    rep["overlay"] = overlay_meta
    return rep


def run_env_covering_manip_trial(
    *,
    covering: str = "printed_polymer",
    gravity_g: float = 1.0,
    trial_name: str | None = None,
) -> dict[str, Any]:
    """Run unwelded tabletop vial pick-and-place under a physical non-biological covering."""
    spec = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod1",
        covering=_visual_covering_for_overlay(covering),
        include_workbench=True,
        include_tote=True,
        include_prop=True,
        dynamic_props=True,
        pelvis_weld_stand=False,
    )
    model = spec.compile()
    overlay_meta = apply_non_bio_covering_and_gravity(
        model,
        covering=covering,
        gravity_g=gravity_g,
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topology = wqp.build_coupling_topology()
    initial_vial = data.body("prop_calibration_vial").xpos.copy()
    targets = wqp.build_pick_place_targets(
        initial_vial,
        data.site("prop_cap_top_site").xpos,
        data.site("prop_grasp_grip_site").xpos,
        data.site("workbench_prop_zone_site").xpos,
        lift_height_m=0.08,
    )
    sole_mu = float(overlay_meta["sole_friction"])
    stepper = umq.UnweldedPickPlaceStepper(
        model,
        topology,
        initial_vial=initial_vial,
        place_object=targets["place_object"],
        q_start=data.qpos[: wqp.ANTHRO_NQ].copy(),
        lift_height_m=0.08,
        tabletop_z=compose_anthro_scene.WORKBENCH_SURFACE_Z,
        reactive_grasp=True,
        gravity_scale_gains=(abs(float(gravity_g) - 1.0) > 1e-6),
        friction_coeff=min(0.70, max(0.05, 0.85 * sole_mu)),
    )
    dt_s = float(model.opt.timestep)
    frame_skip = 5
    dt_ctrl = dt_s * frame_skip
    full_body_id = int(model.body("Full Body").id)
    pelvis_id = int(model.body("pelvis").id)
    vial_id = int(model.body("prop_calibration_vial").id)
    table_id = int(model.body("workbench_workbench_table").id)
    calcn_r_id = int(model.body("calcn_r").id)
    calcn_l_id = int(model.body("calcn_l").id)
    r_foot_bodies = {calcn_r_id, int(model.body("toes_r").id)}
    l_foot_bodies = {calcn_l_id, int(model.body("toes_l").id)}
    hand_bodies = frozenset(
        bid
        for bid in wqp._robot_body_ids(model)
        if _is_hand_body_name(
            str(mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), bid) or "")
        )
    )
    fbuf = np.zeros(6, dtype=np.float64)

    min_com_z = math.inf
    max_tilt = 0.0
    lift_peak_z = -math.inf
    lift_ret = 0
    lift_tot = 0
    tr_ret = 0
    tr_tot = 0
    bilat_steps = 0
    tot_steps = 0
    hand_table_pen = 0
    nan_free = True
    min_foot_con = max(5.0, 20.0 * float(gravity_g))

    for pname in (
        "hover",
        "pre_grasp",
        "pinch_close",
        "lift",
        "hold",
        "transport",
        "place",
    ):
        n_st = int(stepper.phase_steps[pname])
        for step_idx in range(n_st):
            u, _ = stepper.step_phase(model, data, pname, step_idx, n_st, dt_ctrl)
            data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
            aborted = False
            for _ in range(frame_skip):
                mujoco.mj_step(model, data)
                if not wqp.pick_place_state_is_finite(data):
                    nan_free = False
                    aborted = True
                    break
                for ci in range(int(data.ncon)):
                    con = data.contact[ci]
                    b1 = int(model.geom_bodyid[int(con.geom1)])
                    b2 = int(model.geom_bodyid[int(con.geom2)])
                    if (
                        (b1 in hand_bodies and b2 == table_id)
                        or (b2 in hand_bodies and b1 == table_id)
                    ) and float(con.dist) < -0.002:
                        hand_table_pen += 1
            if aborted:
                break
            tot_steps += 1
            mujoco.mj_subtreeVel(model, data)
            min_com_z = min(min_com_z, float(data.body(full_body_id).subtree_com[2]))
            max_tilt = max(max_tilt, sbq.compute_pelvis_tilt_deg(data, pelvis_id))
            r_con, l_con, _ = sbq.compute_foot_floor_contact_forces(
                model,
                data,
                right_foot_bodies=r_foot_bodies,
                left_foot_bodies=l_foot_bodies,
                force_buf=fbuf,
            )
            if r_con >= min_foot_con and l_con >= min_foot_con:
                bilat_steps += 1
            tact = wqp.read_hand_tactile_feedback(
                model,
                data,
                robot_body_ids=stepper.robot_body_ids,
                table_body_id=stepper.table_body_id,
                thumb_body_id=stepper.thumb_body_id,
                index_body_id=stepper.index_body_id,
                force_buf=stepper._tactile_force_buf,
            )
            in_grasp = bool(
                tact.thumb_normal_force_n > 1e-5 or tact.index_normal_force_n > 1e-5
            )
            if pname == "lift":
                lift_tot += 1
                if in_grasp:
                    lift_ret += 1
                lift_peak_z = max(lift_peak_z, float(data.body(vial_id).xpos[2]))
            elif pname == "transport":
                tr_tot += 1
                if in_grasp:
                    tr_ret += 1
        if not nan_free:
            break

    end_vial = data.body(vial_id).xpos.copy()
    place_xy_mm = float(wqp._det_norm(end_vial[:2] - targets["place_object"][:2]) * 1000.0)
    place_z_mm = abs(float(end_vial[2] - targets["place_object"][2])) * 1000.0
    vial_upright = float(data.body(vial_id).xmat.reshape(3, 3)[2, 2])
    lift_gain_mm = (
        float(lift_peak_z - float(initial_vial[2])) * 1000.0
        if math.isfinite(lift_peak_z)
        else 0.0
    )
    lift_retention = float(lift_ret) / float(max(1, lift_tot))
    tr_retention = float(tr_ret) / float(max(1, tr_tot))
    bilat_ratio = float(bilat_steps) / float(max(1, tot_steps))
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)

    failure_reasons: list[str] = []
    if not nan_free:
        failure_reasons.append("nonfinite_state")
    if lift_gain_mm < 35.0:
        failure_reasons.append("lift_height_below_threshold")
    if lift_retention < 0.50:
        failure_reasons.append("lift_grasp_retention_below_threshold")
    if tr_retention < 0.50:
        failure_reasons.append("transport_grasp_retention_below_threshold")
    if place_xy_mm > 30.0:
        failure_reasons.append("place_horizontal_error_above_threshold")
    if place_z_mm > 10.0:
        failure_reasons.append("place_base_height_error_above_threshold")
    if vial_upright < 0.95:
        failure_reasons.append("vial_upright_below_threshold")
    if hand_table_pen > 0:
        failure_reasons.append("hand_table_penetration")
    if min_com_z < 0.78:
        failure_reasons.append("com_z_below_collapse_threshold")
    if max_tilt > 15.0:
        failure_reasons.append("pelvis_tilt_above_threshold")
    if bilat_ratio < 0.90:
        failure_reasons.append("bilateral_support_below_threshold")

    return {
        "schema": "humanoid-robotics/unwelded-env-covering-manip/1",
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "trial_name": trial_name or f"manip_{covering}_g{gravity_g:.3f}",
        "passed": bool(nan_free and not failure_reasons),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "nan_free": bool(nan_free),
        "overlay": overlay_meta,
        "summary": {
            "lift_gain_mm": round(lift_gain_mm, 3),
            "lift_grasp_retention": round(lift_retention, 4),
            "transport_grasp_retention": round(tr_retention, 4),
            "place_horizontal_error_mm": round(place_xy_mm, 3),
            "place_base_height_error_mm": round(place_z_mm, 3),
            "end_vial_upright_cosine": round(vial_upright, 5),
            "hand_table_penetrations": int(hand_table_pen),
            "min_com_z_m": round(min_com_z, 5),
            "max_pelvis_tilt_deg": round(max_tilt, 4),
            "end_pelvis_tilt_deg": round(end_tilt, 4),
            "bilateral_support_ratio": round(bilat_ratio, 4),
        },
    }


def run_env_covering_suite() -> dict[str, Any]:
    """Run full Track E non-biological coverings (metal/plastic/rubber) x Earth/Mars/Moon suite."""
    balance_matrix: dict[str, dict[str, Any]] = {}
    checks: dict[str, bool] = {}

    # 1. Full 4 non-biological coverings x 3 planetary gravities balance + gravity-scaled push matrix.
    for g_name, g_val in GRAVITY_REGIMES.items():
        for cov in NON_BIO_COVERINGS:
            key = f"balance_{g_name}_{cov}"
            res = run_env_covering_balance_trial(
                covering=cov,
                gravity_g=g_val,
                duration_s=5.0,
                trial_name=key,
            )
            balance_matrix[key] = res
            checks[key] = bool(res["passed"])

    # 2. Gravity-scaled bipedal stepping across Earth, Mars, and Moon + physical coverings.
    step_trials: dict[str, dict[str, Any]] = {}
    for key, cov, g_val, s_scale in (
        ("step_earth_printed_metal", "printed_metal", 1.000, 0.65),
        ("step_earth_elastomer_rubber", "elastomer_rubber", 1.000, 0.75),
        ("step_mars_printed_polymer", "printed_polymer", 0.378, 0.68),
        ("step_mars_elastomer_rubber", "elastomer_rubber", 0.378, 0.70),
        ("step_moon_elastomer_rubber", "elastomer_rubber", 0.165, 0.60),
    ):
        res = run_env_covering_step_trial(
            covering=cov,
            gravity_g=g_val,
            num_steps=4,
            stride_scale=s_scale,
            recover_steps=200,
            trial_name=key,
        )
        step_trials[key] = res
        checks[key] = bool(res["passed"])

    # 3. Unwelded tabletop vial manipulation under physical covering inertia (hands unobscured).
    manip_trials: dict[str, dict[str, Any]] = {}
    for key, cov, g_val in (
        ("manip_earth_printed_polymer", "printed_polymer", 1.000),
        ("manip_earth_printed_metal", "printed_metal", 1.000),
        ("manip_earth_elastomer_rubber", "elastomer_rubber", 1.000),
    ):
        res = run_env_covering_manip_trial(
            covering=cov,
            gravity_g=g_val,
            trial_name=key,
        )
        manip_trials[key] = res
        checks[key] = bool(res["passed"])

    # 4. Fail-closed boundary checks (ultra-low ice friction on Moon + extreme push on Mars).
    fail_moon_ice = run_env_covering_balance_trial(
        covering="none",
        gravity_g=0.165,
        duration_s=4.0,
        push_force_n=(35.0, 0.0, 0.0),
        push_start_s=1.5,
        push_duration_s=0.25,
        sole_friction_override=0.05,
        trial_name="fail_closed_moon_ice_slip",
    )
    fail_mars_push = run_env_covering_balance_trial(
        covering="printed_metal",
        gravity_g=0.378,
        duration_s=4.0,
        push_force_n=(0.0, -240.0, 0.0),
        push_start_s=1.5,
        push_duration_s=0.35,
        trial_name="fail_closed_mars_extreme_push",
    )
    checks["fail_closed_moon_ice_slip"] = bool(
        (not fail_moon_ice["passed"])
        and fail_moon_ice["failure_reason"] is not None
        and fail_moon_ice["nan_free"]
    )
    checks["fail_closed_mars_extreme_push"] = bool(
        (not fail_mars_push["passed"])
        and fail_mars_push["failure_reason"] is not None
        and fail_mars_push["nan_free"]
    )

    failure_reasons = [
        f"suite_check_failed:{name}" for name, ok in checks.items() if not ok
    ]
    return {
        "schema": ENV_COVERING_SUITE_SCHEMA,
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "deferred_coverings": dict(DEFERRED_COVERINGS),
        "non_bio_coverings": list(NON_BIO_COVERINGS),
        "gravity_regimes_g": dict(GRAVITY_REGIMES),
        "exploratory_note": (
            "Exploratory agent-run MuJoCo 4.1.0 Milestone 20 Track E physical non-biological "
            "coverings (none, printed_polymer, printed_metal, elastomer_rubber with explicit "
            "sole geom_priority=1 and hands_unobscured=true) and Earth/Mars/Moon gravity "
            "verification suite. bioprinted_skin is explicitly deferred pending "
            "bioprinting-workbench progress."
        ),
        "passed": bool(all(checks.values()) and not failure_reasons),
        "failure_reason": failure_reasons[0] if failure_reasons else None,
        "failure_reasons": failure_reasons,
        "checks": checks,
        "balance_matrix": balance_matrix,
        "stepping_trials": step_trials,
        "manipulation_trials": manip_trials,
        "fail_closed_trials": {
            "fail_closed_moon_ice_slip": fail_moon_ice,
            "fail_closed_mars_extreme_push": fail_mars_push,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Non-biological physical coverings and Earth/Mars/Moon gravity suite."
    )
    parser.add_argument(
        "--mode",
        choices=("balance", "step", "manip", "suite"),
        default="suite",
    )
    parser.add_argument("--covering", choices=NON_BIO_COVERINGS, default="elastomer_rubber")
    parser.add_argument("--gravity-g", type=float, default=1.0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "balance":
        report = run_env_covering_balance_trial(
            covering=args.covering, gravity_g=args.gravity_g
        )
    elif args.mode == "step":
        report = run_env_covering_step_trial(
            covering=args.covering, gravity_g=args.gravity_g
        )
    elif args.mode == "manip":
        report = run_env_covering_manip_trial(
            covering=args.covering, gravity_g=args.gravity_g
        )
    else:
        report = run_env_covering_suite()

    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="ascii")
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
