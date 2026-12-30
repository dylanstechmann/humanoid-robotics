#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "gymnasium>=1.0,<2",
#   "numpy>=2.0,<3",
# ]
# ///
"""Compact M21-M36 floating-base showcase motion-clip exporter & pure-stdlib validator.

Records deterministic 416-muscle floating-base (``pelvis_weld_stand=False``)
rollouts across the Milestone 21-36 tasks (Earth/Mars/Moon locomotion, sports,
domestic, Earth + Mars printable modular assembly, and non-destructive sapling
planting; 17 clips: 10 promoted zero-QP recurrent neural + 7 QP/reference clips,
10/10 promoted recurrent slots across Earth/Mars/Moon) and packs them into a
self-contained pure-ASCII ``<= 250 KiB`` (``256,000`` bytes) JSON bundle at
``robots/anthro-01/showcase/motion-clips.json`` for offline inspection and
future ``living-settlement-sim`` Integration Pulse previews.

All encoding/decoding/validation helpers are pure Python stdlib (zero
third-party imports at module load time) so CI can validate the checked-in
bundle without MuJoCo or NumPy installed.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
Zero wood, zero tree cutting, zero lumber, and ``bioprinted_skin_used: false``.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Sequence
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SHOWCASE_CLIPS_SCHEMA = "humanoid-robotics/anthro-showcase-clips/1"
MAX_BUNDLE_BYTES = 256_000  # Strict <= 250 KiB budget
ANTHRO_NQ = 129
DEFAULT_FRAMES_PER_CLIP = 34
QUAT_SCALE = 1.0 / 32760.0
MAX_QPOS_QUANT_ERR = 2.0e-4

DEFAULT_SHOWCASE_PATH = (
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "motion-clips.json"
)

REQUIRED_CLIP_IDS: tuple[str, ...] = (
    "bipedal_step_gru",
    "bipedal_step_mars_gru",
    "bipedal_step_moon_gru",
    "soccer_goalie_save",
    "tennis_rally_return",
    "tennis_rally_gru",
    "fruit_juicing_press",
    "fruit_juicing_gru",
    "pancake_cooking_flip",
    "pancake_cooking_gru",
    "laundry_handling_fold",
    "laundry_handling_gru",
    "modular_plastic_assembly",
    "modular_plastic_assembly_gru",
    "modular_plastic_assembly_mars_gru",
    "sapling_planting_tamp",
    "sapling_planting_gru",
)

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)


def encode_i16_b64(values: Sequence[float], scale: float) -> str:
    """Quantize floats to little-endian signed int16 with ``scale`` and base64-encode."""
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"scale must be finite and > 0, got {scale}")
    inv = 1.0 / float(scale)
    qvals: list[int] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value in encode_i16_b64: {fv}")
        qi = int(round(fv * inv))
        if qi < -32767:
            qi = -32767
        elif qi > 32767:
            qi = 32767
        qvals.append(qi)
    raw = struct.pack(f"<{len(qvals)}h", *qvals)
    return base64.b64encode(raw).decode("ascii")


def decode_i16_b64(b64: str, count: int, scale: float) -> list[float]:
    """Decode base64 little-endian signed int16 array back to floats in pure stdlib."""
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"scale must be finite and > 0, got {scale}")
    raw = base64.b64decode(b64.encode("ascii"), validate=True)
    expected = int(count) * 2
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for {count} int16 values, got {len(raw)}")
    ints = struct.unpack(f"<{int(count)}h", raw)
    sc = float(scale)
    return [float(qi) * sc for qi in ints]


def decode_clip_frames_stdlib(
    clip: dict[str, Any],
) -> tuple[list[list[float]], dict[str, list[list[float]]]]:
    """Decode a showcase clip's ``qpos[T][129]`` and 7D ``props[name][T][7]`` in pure stdlib."""
    n_frames = int(clip["num_frames"])
    qpos_dim = int(clip["qpos_dim"])
    if n_frames <= 0 or qpos_dim != ANTHRO_NQ:
        raise ValueError(f"Invalid clip dimensions: num_frames={n_frames}, qpos_dim={qpos_dim}")
    qpos_scale = float(clip["qpos_scale"])
    flat_q = decode_i16_b64(str(clip["qpos_i16_b64"]), n_frames * qpos_dim, qpos_scale)
    qpos_frames = [
        flat_q[t * qpos_dim : (t + 1) * qpos_dim] for t in range(n_frames)
    ]

    prop_names = [str(p) for p in clip["prop_names"]]
    n_props = len(prop_names)
    props_out: dict[str, list[list[float]]] = {p: [] for p in prop_names}
    if n_props > 0:
        pos_scale = float(clip["prop_pos_scale"])
        quat_scale = float(clip["prop_quat_scale"])
        flat_pos = decode_i16_b64(
            str(clip["prop_pos_i16_b64"]), n_frames * n_props * 3, pos_scale
        )
        flat_quat = decode_i16_b64(
            str(clip["prop_quat_i16_b64"]), n_frames * n_props * 4, quat_scale
        )
        for t in range(n_frames):
            for p_idx, pname in enumerate(prop_names):
                p0 = (t * n_props + p_idx) * 3
                q0 = (t * n_props + p_idx) * 4
                px, py, pz = flat_pos[p0 : p0 + 3]
                qw, qx, qy, qz = flat_quat[q0 : q0 + 4]
                props_out[pname].append([px, py, pz, qw, qx, qy, qz])
    return qpos_frames, props_out


def validate_showcase_clips_bundle(
    bundle: dict[str, Any],
    *,
    raw_bytes: int | None = None,
    raw_text: str | None = None,
    required_clip_ids: Sequence[str] | None = REQUIRED_CLIP_IDS,
) -> dict[str, Any]:
    """Validate a showcase motion-clip bundle in pure Python stdlib."""
    if not isinstance(bundle, dict):
        raise ValueError("Showcase bundle must be a JSON object")
    if bundle.get("schema") != SHOWCASE_CLIPS_SCHEMA:
        raise ValueError(
            f"Unexpected schema {bundle.get('schema')!r} != {SHOWCASE_CLIPS_SCHEMA!r}"
        )
    if bundle.get("simulation_only") is not True:
        raise ValueError("simulation_only must be True")
    for flag in (
        "physical_operation_authorized",
        "manufacturing_release",
        "protective_functions_qualified",
        "wood_used",
        "bioprinted_skin_used",
    ):
        if bundle.get(flag) is not False:
            raise ValueError(f"{flag} must be False, got {bundle.get(flag)!r}")

    if raw_text is None:
        raw_text = json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    if not raw_text.isascii():
        raise ValueError("Showcase bundle must be strictly pure ASCII")
    for bad in FORBIDDEN_HOST_SUBSTRINGS:
        if bad in raw_text:
            raise ValueError(f"Showcase bundle contains forbidden host path substring {bad!r}")

    n_bytes = len(raw_text.encode("ascii")) if raw_bytes is None else int(raw_bytes)
    if n_bytes > MAX_BUNDLE_BYTES:
        raise ValueError(
            f"Showcase bundle size {n_bytes} bytes exceeds strict <= {MAX_BUNDLE_BYTES} byte budget"
        )

    if int(bundle.get("qpos_dim", -1)) != ANTHRO_NQ:
        raise ValueError(f"qpos_dim must be {ANTHRO_NQ}")
    clips = bundle.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError("clips must be a non-empty list")

    seen_ids: set[str] = set()
    clip_summaries: dict[str, dict[str, Any]] = {}
    max_reported_qerr = 0.0
    for clip in clips:
        cid = str(clip.get("clip_id", ""))
        if not cid or cid in seen_ids:
            raise ValueError(f"Duplicate or empty clip_id: {cid!r}")
        seen_ids.add(cid)
        if clip.get("pelvis_weld_stand") is not False:
            raise ValueError(f"Clip {cid} must be floating-base (pelvis_weld_stand=False)")
        if not clip.get("venue_tag"):
            raise ValueError(f"Clip {cid} missing venue_tag")
        qerr = float(clip.get("max_qpos_quant_err", 1.0))
        if not (math.isfinite(qerr) and qerr <= MAX_QPOS_QUANT_ERR):
            raise ValueError(
                f"Clip {cid} max_qpos_quant_err={qerr:.3e} exceeds {MAX_QPOS_QUANT_ERR:.1e}"
            )
        max_reported_qerr = max(max_reported_qerr, qerr)

        qpos_frames, prop_poses = decode_clip_frames_stdlib(clip)
        for frame in qpos_frames:
            if len(frame) != ANTHRO_NQ or not all(math.isfinite(x) for x in frame):
                raise ValueError(f"Clip {cid} has invalid or non-finite qpos frame")
        for pname, seq in prop_poses.items():
            if len(seq) != len(qpos_frames):
                raise ValueError(f"Clip {cid} prop {pname} frame count mismatch")
            for pose in seq:
                if not all(math.isfinite(x) for x in pose):
                    raise ValueError(f"Clip {cid} prop {pname} has non-finite pose")
                qnorm = math.sqrt(
                    pose[3] ** 2 + pose[4] ** 2 + pose[5] ** 2 + pose[6] ** 2
                )
                if not (0.98 <= qnorm <= 1.02):
                    raise ValueError(
                        f"Clip {cid} prop {pname} non-unit quaternion norm {qnorm:.4f}"
                    )
        clip_summaries[cid] = {
            "num_frames": len(qpos_frames),
            "duration_s": float(clip["duration_s"]),
            "venue_tag": str(clip["venue_tag"]),
            "controller_type": str(clip["controller_type"]),
            "num_props": len(prop_poses),
            "max_qpos_quant_err": qerr,
            "passed": bool(clip.get("metrics", {}).get("passed", False)),
        }

    if required_clip_ids is not None:
        missing = [cid for cid in required_clip_ids if cid not in seen_ids]
        if missing:
            raise ValueError(f"Missing required showcase clip IDs: {missing}")

    return {
        "valid": True,
        "schema": SHOWCASE_CLIPS_SCHEMA,
        "size_bytes": n_bytes,
        "size_kib": round(n_bytes / 1024.0, 2),
        "budget_bytes": MAX_BUNDLE_BYTES,
        "headroom_bytes": MAX_BUNDLE_BYTES - n_bytes,
        "clip_count": len(clips),
        "max_qpos_quant_err": max_reported_qerr,
        "sha256": hashlib.sha256(raw_text.encode("ascii")).hexdigest(),
        "clips": clip_summaries,
    }


def _pack_clip_record(
    *,
    clip_id: str,
    title: str,
    milestone: str,
    task_family: str,
    venue_tag: str,
    controller_type: str,
    policy_relpath: str | None,
    covering: str,
    gravity_g: float,
    duration_s: float,
    qpos_seq: list[list[float]],
    prop_names: list[str],
    prop_pos_seq: list[list[list[float]]],
    prop_quat_seq: list[list[list[float]]],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Quantize sampled qpos + prop poses and verify strict reconstruction error."""
    n_frames = len(qpos_seq)
    if n_frames < 2:
        raise ValueError(f"Clip {clip_id} needs at least 2 frames")

    flat_q: list[float] = []
    max_abs_q = 0.0
    for frame in qpos_seq:
        if len(frame) != ANTHRO_NQ:
            raise ValueError(f"Expected {ANTHRO_NQ} qpos DOFs, got {len(frame)}")
        for v in frame:
            fv = float(v)
            flat_q.append(fv)
            av = abs(fv)
            if av > max_abs_q:
                max_abs_q = av
    qpos_scale = max(1e-6, max_abs_q / 32760.0)
    qpos_b64 = encode_i16_b64(flat_q, qpos_scale)
    dec_q = decode_i16_b64(qpos_b64, len(flat_q), qpos_scale)
    max_qerr = max(abs(a - b) for a, b in zip(flat_q, dec_q, strict=True))
    if max_qerr > MAX_QPOS_QUANT_ERR:
        raise RuntimeError(
            f"Clip {clip_id} qpos quantization error {max_qerr:.3e} > {MAX_QPOS_QUANT_ERR:.1e}"
        )

    flat_pos: list[float] = []
    flat_quat: list[float] = []
    max_abs_pos = 0.0
    for t in range(n_frames):
        for p_idx in range(len(prop_names)):
            pos = prop_pos_seq[t][p_idx]
            quat = prop_quat_seq[t][p_idx]
            qn = math.sqrt(sum(float(c) ** 2 for c in quat)) or 1.0
            for c in pos:
                fc = float(c)
                flat_pos.append(fc)
                if abs(fc) > max_abs_pos:
                    max_abs_pos = abs(fc)
            for c in quat:
                flat_quat.append(float(c) / qn)

    pos_scale = max(1e-5, max_abs_pos / 32760.0)
    prop_pos_b64 = encode_i16_b64(flat_pos, pos_scale) if flat_pos else ""
    prop_quat_b64 = encode_i16_b64(flat_quat, QUAT_SCALE) if flat_quat else ""

    return {
        "clip_id": clip_id,
        "title": title,
        "milestone": milestone,
        "task_family": task_family,
        "venue_tag": venue_tag,
        "controller_type": controller_type,
        "policy_relpath": policy_relpath,
        "covering": covering,
        "gravity_g": round(float(gravity_g), 4),
        "pelvis_weld_stand": False,
        "num_frames": n_frames,
        "duration_s": round(float(duration_s), 4),
        "fps": round(float(n_frames - 1) / max(1e-6, float(duration_s)), 4),
        "qpos_dim": ANTHRO_NQ,
        "qpos_scale": float(f"{qpos_scale:.10g}"),
        "max_qpos_quant_err": float(f"{max_qerr:.4e}"),
        "qpos_i16_b64": qpos_b64,
        "prop_names": list(prop_names),
        "prop_pos_scale": float(f"{pos_scale:.10g}"),
        "prop_quat_scale": float(f"{QUAT_SCALE:.10g}"),
        "prop_pos_i16_b64": prop_pos_b64,
        "prop_quat_i16_b64": prop_quat_b64,
        "metrics": metrics,
    }


def _select_sample_indices(total_steps: int, num_frames: int) -> list[int]:
    """Choose deterministic uniformly-spaced frame indices including 0 and total_steps - 1."""
    if total_steps <= 1:
        return [0]
    n = max(2, min(int(num_frames), int(total_steps)))
    return [int(round(i * (total_steps - 1) / (n - 1))) for i in range(n)]


def _capture_sample(
    model: Any,
    data: Any,
    prop_bids: list[int],
    qpos_seq: list[list[float]],
    prop_pos_seq: list[list[list[float]]],
    prop_quat_seq: list[list[list[float]]],
) -> None:
    qpos_seq.append([float(x) for x in data.qpos[:ANTHRO_NQ]])
    p_pos: list[list[float]] = []
    p_quat: list[list[float]] = []
    for bid in prop_bids:
        p_pos.append([float(x) for x in data.body(bid).xpos])
        p_quat.append([float(x) for x in data.body(bid).xquat])
    prop_pos_seq.append(p_pos)
    prop_quat_seq.append(p_quat)


def _record_soccer_goalie_save(num_frames: int) -> dict[str, Any]:
    import mujoco
    import numpy as np

    from rl.export_policy import ACTION_DIM, compile_policy_numpy, infer_compiled_policy_numpy
    from rl.sports_env import extract_sports_obs
    from tools.anthro import (
        safety_harness_rig as shr,
        soccer_goalie_qp as sg,
        stand_balance_qp as sbq,
    )

    pol_rel = "robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json"
    pol_path = REPO_ROOT / pol_rel
    policy = json.loads(pol_path.read_text(encoding="ascii"))
    compiled = compile_policy_numpy(policy)

    shot = sg.build_default_soccer_shots()[1]  # save_left_mid_10mps
    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    spec, _ = sg.build_soccer_goalie_scene_spec(
        rig_config=cfg, ball_spawn_xyz=shot.start_pos_m, lod="lod0"
    )
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    ball_bid = int(model.body(sg.BALL_BODY_NAME).id)
    ball_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, sg.BALL_GEOM_NAME))
    ball_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "soccer_ball_freejoint"))
    ball_qadr = int(model.jnt_qposadr[ball_jid])
    ball_vadr = int(model.jnt_dofadr[ball_jid])
    pelvis_id = int(model.body("pelvis").id)
    humanoid_bodies = frozenset(range(1, min(104, int(model.nbody))))

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = max(1, int(round(float(shot.duration_s) / step_dt)))
    launch_step = int(round(float(shot.launch_time_s) / step_dt))
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    prop_names = [sg.BALL_BODY_NAME]
    prop_bids = [ball_bid]
    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []

    ball_launched = False
    ball_blocked = False
    goal_conceded = False
    fbuf = np.zeros(6, dtype=np.float64)

    for k in range(total_steps):
        if not ball_launched:
            if k == launch_step:
                data.qpos[ball_qadr : ball_qadr + 3] = shot.start_pos_m
                data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[ball_vadr : ball_vadr + 3] = shot.launch_vel_mps
                data.qvel[ball_vadr + 3 : ball_vadr + 6] = 0.0
                mujoco.mj_forward(model, data)
                ball_launched = True
            else:
                data.qpos[ball_qadr : ball_qadr + 3] = shot.start_pos_m
                data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[ball_vadr : ball_vadr + 6] = 0.0

        obs = extract_sports_obs(
            model,
            data,
            task="soccer_goalie",
            ball_bid=ball_bid,
            monitor=monitor,
            phase_code=0.5 if ball_launched else 0.0,
        )
        data.ctrl[:ACTION_DIM] = infer_compiled_policy_numpy(compiled, obs)
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
            if ball_launched:
                for cid in range(int(data.ncon)):
                    con = data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 != ball_gid and g2 != ball_gid:
                        continue
                    ob = int(model.geom_bodyid[g2 if g1 == ball_gid else g1])
                    if ob in humanoid_bodies:
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(model, data, cid, fbuf)
                        if abs(float(fbuf[0])) > 1e-3:
                            ball_blocked = True
                bp = data.body(ball_bid).xpos
                if (
                    float(bp[1]) >= sg.GOAL_LINE_Y_M
                    and abs(float(bp[0]) - sg.GOAL_CENTER_X_M) <= sg.GOAL_HALF_WIDTH_M
                    and 0.0 <= float(bp[2]) <= sg.GOAL_HEIGHT_M
                ):
                    goal_conceded = True
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    passed = bool(
        rig_sum["nan_free"]
        and ball_blocked
        and not goal_conceded
        and rig_sum["non_rubber_floor_contacts"] == 0
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
        and end_tilt <= 16.0
    )
    return _pack_clip_record(
        clip_id="soccer_goalie_save",
        title="Soccer Goalie 10 m/s Lateral Save (Promoted Neural MLP)",
        milestone="M21",
        task_family="sports",
        venue_tag="recreation_pitch",
        controller_type="neural_mlp",
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "shot_name": shot.name,
            "ball_blocked": ball_blocked,
            "goal_conceded": goal_conceded,
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_tennis_rally_return(num_frames: int) -> dict[str, Any]:
    import mujoco

    from tools.anthro import (
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        tennis_rally_qp as tr,
        workbench_reach_qp as wqp,
    )

    trial = tr.build_default_tennis_trials()[0]  # forehand_straight_return
    feed = trial.feeds[0]
    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=True,
        racket_weld_enabled=True,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    spec, _ = tr.build_tennis_rally_scene_spec(
        rig_config=cfg, ball_spawn_xyz=feed.start_pos_m, lod="lod0"
    )
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topo = wqp.build_coupling_topology()
    ctrl = tr.UnweldedTennisRallyController(model, topo, data_ref=data)
    ctrl.reset(0.05, 0.0)
    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    bjid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tennis_ball_freejoint"))
    qadr, vadr = int(model.jnt_qposadr[bjid]), int(model.jnt_dofadr[bjid])
    pelvis_id = int(model.body("pelvis").id)
    prop_names = ["safety_tennis_racket", "tennis_ball"]
    prop_bids = [int(model.body(n).id) for n in prop_names]

    step_dt = float(model.opt.timestep) * int(tr.TENNIS_FRAME_SKIP)
    total_steps = 280
    launch_step = 80
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []

    launched = False
    min_ball_y = float(feed.start_pos_m[1])
    returned_across_net = False
    ball_bid = int(model.body("tennis_ball").id)

    for k in range(total_steps):
        if k == launch_step:
            data.qpos[qadr : qadr + 3] = feed.start_pos_m
            data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[vadr : vadr + 3] = feed.launch_vel_mps
            data.qvel[vadr + 3 : vadr + 6] = 0.0
            mujoco.mj_forward(model, data)
            launched = True
        elif not launched:
            data.qpos[qadr : qadr + 3] = feed.start_pos_m
            data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[vadr : vadr + 6] = 0.0

        u, _ = ctrl.compute_ctrl(model, data)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(int(tr.TENNIS_FRAME_SKIP)):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
            if launched and k > launch_step + 40:
                bp = data.body(ball_bid).xpos
                if float(bp[1]) < min_ball_y:
                    min_ball_y = float(bp[1])
                if float(bp[1]) <= -4.0 and float(bp[2]) >= 0.914:
                    returned_across_net = True
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    passed = bool(
        rig_sum["nan_free"]
        and returned_across_net
        and rig_sum["racket_floor_scrapes"] == 0
        and rig_sum["non_rubber_floor_contacts"] == 0
        and rig_sum["tether_peak_tension_n"] <= 1e-6
    )
    return _pack_clip_record(
        clip_id="tennis_rally_return",
        title="Tennis Forehand Rally Return (Anchored Racket, 0 Court Scrapes)",
        milestone="M21",
        task_family="sports",
        venue_tag="recreation_court",
        controller_type="qp_reference",
        policy_relpath=None,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "returned_across_net": returned_across_net,
            "racket_floor_scrapes": int(rig_sum["racket_floor_scrapes"]),
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_tennis_rally_gru(num_frames: int) -> dict[str, Any]:
    import mujoco
    import numpy as np

    from rl import neural_obs, recurrent_actor as ra
    from tools.anthro import (
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        tennis_rally_qp as tr,
        workbench_reach_qp as wqp,
    )

    pol_rel = "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json"
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    trial = tr.build_default_tennis_trials()[0]  # forehand_straight_return
    feed = trial.feeds[0]
    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=True,
        racket_weld_enabled=True,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    spec, _ = tr.build_tennis_rally_scene_spec(
        rig_config=cfg, ball_spawn_xyz=feed.start_pos_m, lod="lod0"
    )
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    step_dt = float(model.opt.timestep) * int(tr.TENNIS_FRAME_SKIP)
    total_steps = max(1, int(round(float(trial.duration_s) / step_dt)))
    launch_step = max(1, int(round(float(feed.launch_time_s) / step_dt)))
    obs_builder = neural_obs.TennisObsBuilder(
        model, data, launch_time_s=float(feed.launch_time_s), total_steps=total_steps
    )

    bjid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tennis_ball_freejoint"))
    qadr, vadr = int(model.jnt_qposadr[bjid]), int(model.jnt_dofadr[bjid])
    ball_bid = int(model.body(tr.TENNIS_BALL_BODY_NAME).id)
    ball_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tr.TENNIS_BALL_GEOM_NAME))
    racket_gids = frozenset(
        int(gid)
        for gid in range(int(model.ngeom))
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("racket_")
    )
    net_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tr.TENNIS_NET_GEOM_NAME))
    floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    pelvis_id = int(model.body("pelvis").id)
    prop_names = ["safety_tennis_racket", "tennis_ball"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []

    launched = False
    struck = False
    hit_net = False
    crossed_net = False
    net_cross_z: float | None = None
    landed_xy: tuple[float, float] | None = None
    prev_y = float(feed.start_pos_m[1])
    fbuf = np.zeros(6, dtype=np.float64)

    for k in range(total_steps):
        if not launched:
            if k == launch_step:
                data.qpos[qadr : qadr + 3] = feed.start_pos_m
                data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[vadr : vadr + 3] = feed.launch_vel_mps
                data.qvel[vadr + 3 : vadr + 6] = 0.0
                mujoco.mj_forward(model, data)
                launched = True
            else:
                data.qpos[qadr : qadr + 3] = feed.start_pos_m
                data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[vadr : vadr + 6] = 0.0

        obs = obs_builder.build(model, data, monitor, k)
        u = ra.step_any_policy_numpy(compiled, obs)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(int(tr.TENNIS_FRAME_SKIP)):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
            if launched:
                bp = data.body(ball_bid).xpos
                for cid in range(int(data.ncon)):
                    con = data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 != ball_gid and g2 != ball_gid:
                        continue
                    og = g2 if g1 == ball_gid else g1
                    fbuf.fill(0.0)
                    mujoco.mj_contactForce(model, data, cid, fbuf)
                    fn = abs(float(fbuf[0]))
                    if og in racket_gids and fn > 1e-3:
                        struck = True
                    elif struck and og == net_gid and fn > 1e-3:
                        hit_net = True
                    elif struck and og == floor_gid and landed_xy is None and fn > 1e-3:
                        if float(bp[1]) <= tr.TENNIS_NET_Y_M:
                            landed_xy = (float(bp[0]), float(bp[1]))
                if struck and not crossed_net and prev_y > tr.TENNIS_NET_Y_M >= float(bp[1]):
                    crossed_net = True
                    net_cross_z = float(bp[2])
                prev_y = float(bp[1])
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    in_box = bool(
        landed_xy is not None
        and tr.OPPONENT_BOX_X_MIN <= landed_xy[0] <= tr.OPPONENT_BOX_X_MAX
        and tr.OPPONENT_BOX_Y_MIN <= landed_xy[1] <= tr.OPPONENT_BOX_Y_MAX
    )
    passed = bool(
        rig_sum["nan_free"]
        and struck
        and crossed_net
        and not hit_net
        and (net_cross_z or 0.0) > tr.TENNIS_NET_HEIGHT_M
        and in_box
        and rig_sum["racket_floor_scrapes"] == 0
        and rig_sum["non_rubber_floor_contacts"] == 0
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
        and end_tilt <= 16.0
    )
    return _pack_clip_record(
        clip_id="tennis_rally_gru",
        title="Tennis Forehand Rally Return (Promoted Zero-QP Recurrent GRU)",
        milestone="M28",
        task_family="sports",
        venue_tag="recreation_court",
        controller_type="neural_decoupled_gru",
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "struck": struck,
            "crossed_net": crossed_net,
            "net_cross_z_m": None if net_cross_z is None else round(float(net_cross_z), 3),
            "landed_xy_m": None if landed_xy is None else [round(landed_xy[0], 3), round(landed_xy[1], 3)],
            "in_box": in_box,
            "racket_floor_scrapes": int(rig_sum["racket_floor_scrapes"]),
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_fruit_juicing_press(num_frames: int) -> dict[str, Any]:
    import mujoco

    from tools.anthro import (
        fruit_juicing_qp as fjq,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    spec, _ = fjq.build_fruit_juicing_scene_spec(rig_config=cfg, lod="lod0", covering="none")
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topo = wqp.build_coupling_topology()
    ctrl = fjq.UnweldedFruitJuicingController(model, topo, data_ref=data)
    ctrl.reset(0.05, 0.0)
    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    prop_names = ["citrus_fruit", "juicer_lever", "juicer_plunger_body"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    base_bid = int(model.body("juicer_base").id)
    lever_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fjq.JUICER_LEVER_JOINT))
    lever_qadr = int(model.jnt_qposadr[lever_jid])

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = 1550
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []
    max_lever_rad = 0.0
    min_base_upright_cos = 1.0

    for k in range(total_steps):
        u, _ = ctrl.compute_ctrl(model, data)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
        ang_rad = abs(float(data.qpos[lever_qadr]))
        if ang_rad > max_lever_rad:
            max_lever_rad = ang_rad
        bcos = float(data.body(base_bid).xmat.reshape(3, 3)[2, 2])
        if bcos < min_base_upright_cos:
            min_base_upright_cos = bcos
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    passed = bool(
        rig_sum["nan_free"]
        and max_lever_rad >= 0.48
        and min_base_upright_cos >= 0.96
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
    )
    return _pack_clip_record(
        clip_id="fruit_juicing_press",
        title="Whole-Citrus Fruit Juicing & Toggle-Cam Press",
        milestone="M22",
        task_family="domestic",
        venue_tag="habitat_kitchen",
        controller_type="qp_reference",
        policy_relpath=None,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "max_lever_rad": round(float(max_lever_rad), 4),
            "max_lever_angle_deg": round(float(math.degrees(max_lever_rad)), 2),
            "min_base_upright_cos": round(float(min_base_upright_cos), 5),
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_pancake_cooking_flip(
    num_frames: int, *, neural_policy_relpath: str | None = None
) -> dict[str, Any]:
    import mujoco

    from rl import distill_domestic_policy as ddp, recurrent_actor as ra
    from tools.anthro import (
        pancake_cooking_qp as pcq,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    spec, _ = pcq.build_pancake_cooking_scene_spec(rig_config=cfg, lod="lod0", covering="none")
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    use_neural = neural_policy_relpath is not None and (REPO_ROOT / neural_policy_relpath).exists()
    compiled: Any = None
    ctrl: Any = None
    ctrl_type = "qp_reference"
    pol_rel: str | None = None
    if use_neural:
        assert neural_policy_relpath is not None
        pol = json.loads((REPO_ROOT / neural_policy_relpath).read_text(encoding="ascii"))
        compiled = ra.compile_any_policy_numpy(pol)
        ra.reset_any_policy_numpy(compiled)
        ctrl_type = "neural_decoupled_gru" if ra.is_recurrent_policy(pol) else "neural_decoupled"
        pol_rel = neural_policy_relpath
    else:
        topo = wqp.build_coupling_topology()
        ctrl = pcq.UnweldedPancakeCookingController(model, topo, data_ref=data, flip_target="plate")
        ctrl.reset(0.05, 0.0)

    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    prop_names = ["pancake_disc", "batter_ladle", "kitchen_spatula"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    pancake_bid = int(model.body("pancake_disc").id)

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = 1100
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []

    for k in range(total_steps):
        if use_neural:
            obs = ddp.extract_domestic_obs(
                model,
                data,
                task="pancake_cooking",
                phase_norm=min(1.0, float(k) / float(max(1, total_steps - 1))),
                monitor=monitor,
            )
            u = ra.step_any_policy_numpy(compiled, obs)
        else:
            u, _ = ctrl.compute_ctrl(model, data)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    rmat = data.body(pancake_bid).xmat.reshape(3, 3)
    up_cos = float(rmat[2, 2])
    passed = bool(
        rig_sum["nan_free"]
        and up_cos <= -0.80
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
    )
    return _pack_clip_record(
        clip_id="pancake_cooking_flip",
        title=(
            "Pancake Cooking & 180-deg Spatula Flip (Promoted Recurrent GRU)"
            if use_neural
            else "Pancake Cooking & 180-deg Spatula Flip to Plate"
        ),
        milestone="M24" if use_neural else "M22",
        task_family="domestic",
        venue_tag="habitat_kitchen",
        controller_type=ctrl_type,
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "end_pancake_up_cos": round(float(up_cos), 4),
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_laundry_handling_fold(
    num_frames: int, *, neural_policy_relpath: str | None = None
) -> dict[str, Any]:
    import mujoco

    from rl import distill_domestic_policy as ddp, recurrent_actor as ra
    from tools.anthro import (
        laundry_handling_qp as lhq,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    spec, _ = lhq.build_laundry_handling_scene_spec(
        rig_config=cfg, garment_tier="flexcomp_cloth", lod="lod0", covering="none"
    )
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    use_neural = neural_policy_relpath is not None and (REPO_ROOT / neural_policy_relpath).exists()
    compiled: Any = None
    ctrl: Any = None
    ctrl_type = "qp_reference"
    pol_rel: str | None = None
    if use_neural:
        assert neural_policy_relpath is not None
        pol = json.loads((REPO_ROOT / neural_policy_relpath).read_text(encoding="ascii"))
        compiled = ra.compile_any_policy_numpy(pol)
        ra.reset_any_policy_numpy(compiled)
        ctrl_type = "neural_decoupled_gru" if ra.is_recurrent_policy(pol) else "neural_decoupled"
        pol_rel = neural_policy_relpath
    else:
        topo = wqp.build_coupling_topology()
        ctrl = lhq.UnweldedLaundryHandlingController(
            model, topo, data_ref=data, garment_tier="flexcomp_cloth"
        )
        ctrl.reset(0.05, 0.0)

    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    prop_names = [
        "board_left_wing",
        "board_front_right_wing",
        "cloth_garment_cloth_0",
        "cloth_garment_cloth_5",
        "cloth_garment_cloth_30",
        "cloth_garment_cloth_35",
    ]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    cloth_bids = [
        i for i in range(int(model.nbody)) if str(model.body(i).name).startswith("cloth_garment_cloth_")
    ]
    basket_bid = int(model.body("laundry_basket").id)

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = 1100
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []

    for k in range(total_steps):
        if use_neural:
            obs = ddp.extract_domestic_obs(
                model,
                data,
                task="laundry_handling",
                phase_norm=min(1.0, float(k) / float(max(1, total_steps - 1))),
                monitor=monitor,
            )
            u = ra.step_any_policy_numpy(compiled, obs)
        else:
            u, _ = ctrl.compute_ctrl(model, data)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    bpos = data.body(basket_bid).xpos
    in_basket = 0
    for bid in cloth_bids:
        cp = data.body(bid).xpos
        if (
            abs(float(cp[0]) - float(bpos[0])) <= 0.165
            and abs(float(cp[1]) - float(bpos[1])) <= 0.165
            and float(cp[2]) >= float(bpos[2]) - 0.08
        ):
            in_basket += 1
    in_basket_frac = float(in_basket) / float(max(1, len(cloth_bids)))
    passed = bool(
        rig_sum["nan_free"]
        and in_basket_frac >= 0.90
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
    )
    return _pack_clip_record(
        clip_id="laundry_handling_fold",
        title=(
            "6x6 Deformable Cloth 3-Wing Fold & Basket (Promoted Recurrent GRU)"
            if use_neural
            else "6x6 Deformable <flexcomp> Cloth 3-Wing Fold & Basket"
        ),
        milestone="M24" if use_neural else "M22",
        task_family="domestic",
        venue_tag="habitat_utility",
        controller_type=ctrl_type,
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "garment_tier": "flexcomp_cloth",
            "in_basket_fraction": round(in_basket_frac, 4),
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_modular_plastic_assembly(
    num_frames: int, *, neural_policy_relpath: str | None = None
) -> dict[str, Any]:
    import mujoco

    from rl import distill_assembly_policy as dap, recurrent_actor as ra
    from tools.anthro import (
        env_covering_suite as ecs,
        modular_plastic_assembly_qp as mpa,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    spec, meta = mpa.build_modular_assembly_scene_spec(
        gravity_g=1.0,
        covering="elastomer_rubber",
        panel_mass_kg=1.20,
        include_pin_stage=True,
        lod="lod0",
    )
    model = spec.compile()
    ecs.apply_non_bio_covering_and_gravity(model, covering="elastomer_rubber", gravity_g=1.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topo = wqp.build_coupling_topology()
    ctrl_ref = mpa.UnweldedModularAssemblyController(
        model,
        topo,
        data_ref=data,
        covering="elastomer_rubber",
        gravity_g=1.0,
        include_pin_stage=True,
    )
    ctrl_ref.reset(0.05, 0.0, data=data)

    use_neural = neural_policy_relpath is not None and (REPO_ROOT / neural_policy_relpath).exists()
    compiled: Any = None
    ctrl_type = "qp_reference"
    pol_rel: str | None = None
    if use_neural:
        assert neural_policy_relpath is not None
        pol = json.loads((REPO_ROOT / neural_policy_relpath).read_text(encoding="ascii"))
        compiled = ra.compile_any_policy_numpy(pol)
        ra.reset_any_policy_numpy(compiled)
        ctrl_type = "neural_decoupled_gru" if ra.is_recurrent_policy(pol) else "neural_decoupled"
        pol_rel = neural_policy_relpath

    rig_cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    monitor = shr.SafetyRigMonitor(model, rig_cfg)
    monitor.sample_substep(model, data)

    prop_names = ["polymer_wall_panel", "metal_alignment_pin"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    panel_bid = int(model.body("polymer_wall_panel").id)
    slot_xy = meta["jig_slot_xy_m"]

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = int(ctrl_ref.total_steps) + 40
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []

    for k in range(total_steps):
        if use_neural:
            obs = dap.extract_assembly_obs(
                model,
                data,
                task="modular_plastic_assembly",
                phase_norm=min(1.0, float(k) / float(max(1, total_steps - 1))),
                monitor=monitor,
            )
            u = ra.step_any_policy_numpy(compiled, obs)
        else:
            u, _ = ctrl_ref.compute_ctrl(model, data, ctrl_step=k, dt_ctrl=step_dt)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    ppos = data.body(panel_bid).xpos
    xy_err_mm = 1000.0 * math.hypot(
        float(ppos[0]) - float(slot_xy[0]), float(ppos[1]) - float(slot_xy[1])
    )
    upright_cos = float(data.body(panel_bid).xmat.reshape(3, 3)[2, 2])
    passed = bool(
        rig_sum["nan_free"]
        and xy_err_mm <= 8.0
        and upright_cos >= 0.97
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
    )
    return _pack_clip_record(
        clip_id="modular_plastic_assembly",
        title=(
            "Modular Polymer+Elastomer+Metal Assembly (Promoted Recurrent GRU)"
            if use_neural
            else "Modular Polymer+Elastomer+Metal Pin & Panel Assembly (Zero Wood)"
        ),
        milestone="M24" if use_neural else "M23",
        task_family="assembly",
        venue_tag="habitat_fab_bay",
        controller_type=ctrl_type,
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "panel_xy_err_mm": round(xy_err_mm, 3),
            "panel_upright_cos": round(upright_cos, 4),
            "wood_used": False,
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_sapling_planting_tamp(
    num_frames: int, *, neural_policy_relpath: str | None = None
) -> dict[str, Any]:
    import mujoco

    from rl import distill_assembly_policy as dap, recurrent_actor as ra
    from tools.anthro import (
        env_covering_suite as ecs,
        safety_harness_rig as shr,
        sapling_planting_qp as spp,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    spec, meta = spp.build_sapling_planting_scene_spec(
        gravity_g=1.0,
        covering="elastomer_rubber",
        lod="lod0",
    )
    model = spec.compile()
    ecs.apply_non_bio_covering_and_gravity(model, covering="elastomer_rubber", gravity_g=1.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    topo = wqp.build_coupling_topology()
    ctrl_ref = spp.UnweldedSaplingPlantingController(
        model,
        topo,
        data_ref=data,
        covering="elastomer_rubber",
        gravity_g=1.0,
    )
    ctrl_ref.reset(0.05, 0.0)

    use_neural = neural_policy_relpath is not None and (REPO_ROOT / neural_policy_relpath).exists()
    compiled: Any = None
    ctrl_type = "qp_reference"
    pol_rel: str | None = None
    if use_neural:
        assert neural_policy_relpath is not None
        pol = json.loads((REPO_ROOT / neural_policy_relpath).read_text(encoding="ascii"))
        compiled = ra.compile_any_policy_numpy(pol)
        ra.reset_any_policy_numpy(compiled)
        ctrl_type = "neural_decoupled_gru" if ra.is_recurrent_policy(pol) else "neural_decoupled"
        pol_rel = neural_policy_relpath

    rig_cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    monitor = shr.SafetyRigMonitor(model, rig_cfg)
    monitor.sample_substep(model, data)

    prop_names = ["potted_sapling"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    sap_bid = int(model.body("potted_sapling").id)
    planter_xy = meta["planter_box_xy_m"]

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = int(ctrl_ref.total_steps) + 30
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []

    for k in range(total_steps):
        if use_neural:
            obs = dap.extract_assembly_obs(
                model,
                data,
                task="sapling_planting",
                phase_norm=min(1.0, float(k) / float(max(1, total_steps - 1))),
                monitor=monitor,
            )
            u = ra.step_any_policy_numpy(compiled, obs)
        else:
            u, _ = ctrl_ref.compute_ctrl(model, data, ctrl_step=k, dt_ctrl=step_dt)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    spos = data.body(sap_bid).xpos
    xy_err_mm = 1000.0 * math.hypot(
        float(spos[0]) - float(planter_xy[0]), float(spos[1]) - float(planter_xy[1])
    )
    stem_cos = float(data.body(sap_bid).xmat.reshape(3, 3)[2, 2])
    passed = bool(
        rig_sum["nan_free"]
        and xy_err_mm <= 35.0
        and stem_cos >= 0.96
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.78
    )
    return _pack_clip_record(
        clip_id="sapling_planting_tamp",
        title=(
            "Non-Destructive Sapling Planting & Soil Tamp (Promoted Recurrent GRU)"
            if use_neural
            else "Non-Destructive Sapling Planting & Knee-Flex Soil Tamping"
        ),
        milestone="M24" if use_neural else "M23",
        task_family="stewardship",
        venue_tag="habitat_greenhouse",
        controller_type=ctrl_type,
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "planter_xy_err_mm": round(xy_err_mm, 3),
            "stem_upright_cos": round(stem_cos, 4),
            "wood_used": False,
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_sapling_planting_gru(num_frames: int) -> dict[str, Any]:
    import mujoco

    from rl import neural_obs, recurrent_actor as ra
    from tools.anthro import (
        compose_anthro_scene,
        env_covering_suite as ecs,
        safety_harness_rig as shr,
        sapling_planting_qp as spp,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    pol_rel = "robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json"
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    sap_layout = spp.sapling_scene_layout_from_policy(pol)
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    spec, meta = spp.build_sapling_planting_scene_spec(
        gravity_g=1.0,
        covering="elastomer_rubber",
        scene_layout=sap_layout,
        lod="lod0",
    )
    model = spec.compile()
    ecs.apply_non_bio_covering_and_gravity(model, covering="elastomer_rubber", gravity_g=1.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    rig_cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.30,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    monitor = shr.SafetyRigMonitor(model, rig_cfg)
    monitor.reset()

    prop_names = ["potted_sapling"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    sap_bid = int(model.body(spp.SAPLING_BODY_NAME).id)
    planter_xy = meta["planter_box_xy_m"]
    pot_gids = set(spp.sapling_pot_geom_ids(model))
    tamp_l_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spp.TAMP_PAD_L_GEOM))
    tamp_r_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spp.TAMP_PAD_R_GEOM))
    hand_bids = frozenset(
        int(model.body(nm).id)
        for nm in (list(wqp.HAND_COLLISION_BODIES_L) + list(wqp.HAND_COLLISION_BODIES_R))
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
    )

    obs_builder = neural_obs.AssemblyObsBuilder(
        model, data, task="sapling_planting", gravity_g=1.0
    )
    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    s1_steps = int(pol["handoff_step"])
    total_steps = int(obs_builder.total_steps)
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []
    init_pz = float(data.body(pelvis_id).xpos[2])
    min_s2_pz = init_pz
    init_sap_z = float(data.body(sap_bid).xpos[2])
    wb_z = float(compose_anthro_scene.WORKBENCH_SURFACE_Z)
    max_lift_m = 0.0
    peak_rb_n = 0.0
    peak_tamp_n = 0.0
    tamp_l = 0
    tamp_r = 0
    sap_floor_drop = False

    import numpy as np

    cf_arr = np.zeros(6, dtype=np.float64)

    for k in range(total_steps):
        obs = obs_builder.build(model, data, monitor, k)
        u = ra.step_any_policy_numpy(compiled, obs)
        data.ctrl[: wqp.ANTHRO_NU] = np.clip(u[: wqp.ANTHRO_NU], 0.0, 1.0)
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
            sap_z = float(data.body(sap_bid).xpos[2])
            max_lift_m = max(max_lift_m, sap_z - init_sap_z)
            if sap_z < wb_z - 0.12:
                sap_floor_drop = True
            in_s2 = k >= s1_steps
            if in_s2:
                min_s2_pz = min(min_s2_pz, float(data.body(pelvis_id).xpos[2]))
            rbf = 0.0
            tf = 0.0
            for ci in range(int(data.ncon)):
                con = data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                if (g1 in pot_gids and b2 in hand_bids) or (g2 in pot_gids and b1 in hand_bids):
                    mujoco.mj_contactForce(model, data, ci, cf_arr)
                    rbf += float(wqp._det_norm(cf_arr[:3]))
                if in_s2 and ((g1 == tamp_l_gid and b2 in hand_bids) or (g2 == tamp_l_gid and b1 in hand_bids)):
                    mujoco.mj_contactForce(model, data, ci, cf_arr)
                    fn = float(wqp._det_norm(cf_arr[:3]))
                    if fn > 0.5:
                        tamp_l += 1
                        tf += fn
                if in_s2 and ((g1 == tamp_r_gid and b2 in hand_bids) or (g2 == tamp_r_gid and b1 in hand_bids)):
                    mujoco.mj_contactForce(model, data, ci, cf_arr)
                    fn = float(wqp._det_norm(cf_arr[:3]))
                    if fn > 0.5:
                        tamp_r += 1
                        tf += fn
            if rbf > peak_rb_n:
                peak_rb_n = rbf
            if tf > peak_tamp_n:
                peak_tamp_n = tf
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    spos = data.body(sap_bid).xpos
    xy_err_mm = 1000.0 * math.hypot(
        float(spos[0]) - float(planter_xy[0]), float(spos[1]) - float(planter_xy[1])
    )
    z_err_mm = 1000.0 * abs(float(spos[2]) - (wb_z + float(spp.PLANTER_BASE_THICKNESS_M)))
    stem_cos = float(data.body(sap_bid).xmat.reshape(3, 3)[2, 2])
    crouch_mm = max(0.0, (init_pz - min_s2_pz) * 1000.0)
    upright_recovery_err_mm = abs(float(data.body(pelvis_id).xpos[2]) - init_pz) * 1000.0
    passed = bool(
        rig_sum["nan_free"]
        and not sap_floor_drop
        and max_lift_m * 1000.0 >= 50.0
        and xy_err_mm <= 36.0
        and z_err_mm <= 18.0
        and stem_cos >= 0.96
        and peak_rb_n <= 85.0
        and tamp_l > 0
        and tamp_r > 0
        and peak_tamp_n <= 80.0
        and crouch_mm >= 12.0
        and upright_recovery_err_mm <= 22.0
        and rig_sum["tether_peak_tension_n"] <= 1.0
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.78
        and end_tilt <= 8.5
        and int(rig_sum["non_rubber_floor_contacts"]) == 0
    )
    return _pack_clip_record(
        clip_id="sapling_planting_gru",
        title="Non-Destructive Sapling Planting & Tamp (Promoted 2-Skill Hierarchical GRU)",
        milestone="M35",
        task_family="stewardship",
        venue_tag="habitat_greenhouse",
        controller_type="neural_hierarchical_gru",
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "sapling_scene_layout": sap_layout,
            "handoff_step": int(pol["handoff_step"]),
            "planter_xy_err_mm": round(xy_err_mm, 3),
            "planter_z_err_mm": round(z_err_mm, 3),
            "stem_upright_cos": round(stem_cos, 4),
            "peak_rootball_n": round(peak_rb_n, 2),
            "peak_tamp_n": round(peak_tamp_n, 2),
            "crouch_mm": round(crouch_mm, 2),
            "upright_recovery_err_mm": round(upright_recovery_err_mm, 2),
            "tamp_l": int(tamp_l),
            "tamp_r": int(tamp_r),
            "wood_used": False,
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_modular_plastic_assembly_gru(num_frames: int) -> dict[str, Any]:
    import mujoco

    from rl import neural_obs, recurrent_actor as ra
    from tools.anthro import (
        env_covering_suite as ecs,
        modular_plastic_assembly_qp as mpa,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    pol_rel = "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json"
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    spec, meta = mpa.build_modular_assembly_scene_spec(
        gravity_g=1.0,
        covering="elastomer_rubber",
        panel_mass_kg=mpa.PANEL_DEFAULT_MASS_KG,
        include_pin_stage=False,
        lod="lod0",
    )
    model = spec.compile()
    ecs.apply_non_bio_covering_and_gravity(model, covering="elastomer_rubber", gravity_g=1.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    rig_cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    monitor = shr.SafetyRigMonitor(model, rig_cfg)
    monitor.reset()

    prop_names = ["polymer_wall_panel"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    panel_bid = int(model.body(mpa.PANEL_BODY_NAME).id)
    slot_xy = meta["jig_slot_xy_m"]

    obs_builder = neural_obs.AssemblyObsBuilder(
        model, data, task="modular_plastic_assembly", gravity_g=1.0
    )
    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = int(obs_builder.total_steps)
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []

    for k in range(total_steps):
        obs = obs_builder.build(model, data, monitor, k)
        u = ra.step_any_policy_numpy(compiled, obs)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    ppos = data.body(panel_bid).xpos
    xy_err_mm = 1000.0 * math.hypot(
        float(ppos[0]) - float(slot_xy[0]), float(ppos[1]) - float(slot_xy[1])
    )
    upright_cos = float(data.body(panel_bid).xmat.reshape(3, 3)[2, 2])
    passed = bool(
        rig_sum["nan_free"]
        and xy_err_mm <= 8.0
        and upright_cos >= 0.97
        and rig_sum["tether_peak_tension_n"] <= 1.0
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.78
        and end_tilt <= 8.5
    )
    return _pack_clip_record(
        clip_id="modular_plastic_assembly_gru",
        title="Modular Polymer Panel Assembly (Promoted Zero-QP Recurrent GRU)",
        milestone="M24",
        task_family="assembly",
        venue_tag="habitat_fab_bay",
        controller_type="neural_decoupled_gru",
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "panel_xy_err_mm": round(xy_err_mm, 3),
            "panel_upright_cos": round(upright_cos, 5),
            "wood_used": False,
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_modular_plastic_assembly_mars_gru(num_frames: int) -> dict[str, Any]:
    import mujoco
    import numpy as np

    from rl import neural_obs, recurrent_actor as ra
    from tools.anthro import (
        env_covering_suite as ecs,
        modular_plastic_assembly_qp as mpa,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    pol_rel = (
        "robots/anthro-01/policies/assembly/"
        "trained_modular_plastic_assembly_mars_gru_colab.json"
    )
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    spec, meta = mpa.build_modular_assembly_scene_spec(
        gravity_g=0.378,
        covering="printed_polymer",
        panel_mass_kg=mpa.PANEL_DEFAULT_MASS_KG,
        include_pin_stage=False,
        lod="lod0",
    )
    model = spec.compile()
    ecs.apply_non_bio_covering_and_gravity(
        model, covering="printed_polymer", gravity_g=0.378
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    rig_cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="printed_polymer",
        gravity_g=0.378,
    )
    monitor = shr.SafetyRigMonitor(model, rig_cfg)
    monitor.reset()

    prop_names = ["polymer_wall_panel"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    panel_bid = int(model.body(mpa.PANEL_BODY_NAME).id)
    slot_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, mpa.JIG_SLOT_SITE))
    slot_xyz = data.site_xpos[slot_sid].copy()
    init_panel_z = float(data.body(panel_bid).xpos[2])

    obs_builder = neural_obs.AssemblyObsBuilder(
        model, data, task="modular_plastic_assembly", gravity_g=0.378
    )
    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = int(obs_builder.total_steps)
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []
    max_lift_mm = 0.0

    for k in range(total_steps):
        obs = obs_builder.build(model, data, monitor, k)
        u = np.clip(
            np.asarray(ra.step_any_policy_numpy(compiled, obs), dtype=np.float64),
            0.0,
            1.0,
        )
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
            lift_mm = (float(data.body(panel_bid).xpos[2]) - init_panel_z) * 1000.0
            if lift_mm > max_lift_mm:
                max_lift_mm = lift_mm
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    ppos = data.body(panel_bid).xpos
    xy_err_mm = 1000.0 * math.hypot(
        float(ppos[0]) - float(slot_xyz[0]), float(ppos[1]) - float(slot_xyz[1])
    )
    z_err_mm = 1000.0 * abs(float(ppos[2]) - float(slot_xyz[2]))
    upright_cos = float(data.body(panel_bid).xmat.reshape(3, 3)[2, 2])
    passed = bool(
        rig_sum["nan_free"]
        and max_lift_mm >= 50.0
        and xy_err_mm <= 8.0
        and z_err_mm <= 15.0
        and upright_cos >= 0.97
        and rig_sum["tether_peak_tension_n"] <= 1.0
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.78
        and end_tilt <= 8.5
    )
    return _pack_clip_record(
        clip_id="modular_plastic_assembly_mars_gru",
        title="Martian 0.378 g Modular Polymer Panel Assembly (Promoted Zero-QP Recurrent GRU)",
        milestone="M36",
        task_family="assembly",
        venue_tag="martian_fab_bay",
        controller_type="neural_decoupled_gru",
        policy_relpath=pol_rel,
        covering="printed_polymer",
        gravity_g=0.378,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "panel_xy_err_mm": round(xy_err_mm, 3),
            "panel_z_err_mm": round(z_err_mm, 3),
            "panel_upright_cos": round(upright_cos, 5),
            "max_lift_mm": round(max_lift_mm, 2),
            "wood_used": False,
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_fruit_juicing_gru(num_frames: int) -> dict[str, Any]:
    import mujoco
    import numpy as np

    from rl import neural_obs, recurrent_actor as ra
    from tools.anthro import (
        compose_anthro_scene,
        fruit_juicing_qp as fjq,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    pol_rel = "robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json"
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    spec, _ = fjq.build_fruit_juicing_scene_spec(rig_config=cfg, lod="lod0", covering="none")
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)
    obs_builder = neural_obs.FruitJuicingObsBuilder(model, data, total_steps=1860)
    obs_builder.reset(model, data)

    prop_names = ["citrus_fruit", "juicer_lever", "juicer_plunger_body"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    fruit_bid = int(model.body(fjq.FRUIT_BODY_NAME).id)
    base_bid = int(model.body(fjq.JUICER_BASE_BODY).id)
    lever_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fjq.JUICER_LEVER_JOINT))
    lever_qadr = int(model.jnt_qposadr[lever_jid])
    fruit_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fjq.FRUIT_GEOM_NAME))
    plunger_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fjq.JUICER_PLUNGER_GEOM))
    cup_sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "juicer_press_cup_site"))
    all_hand_bids = frozenset(
        int(model.body(nm).id)
        for nm in (list(wqp.HAND_COLLISION_BODIES_L) + list(wqp.HAND_COLLISION_BODIES_R))
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
    )
    wb_z = float(compose_anthro_scene.WORKBENCH_SURFACE_Z)

    frame_skip = 5
    dt_sub = float(model.opt.timestep)
    step_dt = dt_sub * frame_skip
    total_steps = int(obs_builder.total_steps)
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []
    fruit_loaded = False
    max_lever_rad = 0.0
    max_crush_n = 0.0
    juice_ml = 0.0
    min_base_upright_cos = 1.0
    pinches = 0
    fbuf = np.zeros(6, dtype=np.float64)

    for k in range(total_steps):
        obs = obs_builder.build(model, data, monitor, k)
        u = np.clip(
            np.asarray(ra.step_any_policy_numpy(compiled, obs), dtype=np.float64),
            0.0,
            1.0,
        )
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
            f_xyz = data.body(fruit_bid).xpos
            f_up = data.body(fruit_bid).xmat.reshape(3, 3)[:, 2]
            f_ctr = f_xyz + float(fjq.FRUIT_HALF_CYL_M) * f_up
            cup_xyz = data.site_xpos[cup_sid]
            in_cup = (
                math.hypot(float(f_ctr[0] - cup_xyz[0]), float(f_ctr[1] - cup_xyz[1])) < 0.088
                and (wb_z + 0.030) <= float(f_ctr[2]) <= (wb_z + 0.185)
            )
            if in_cup:
                fruit_loaded = True
            bcos = float(data.body(base_bid).xmat.reshape(3, 3)[2, 2])
            if bcos < min_base_upright_cos:
                min_base_upright_cos = bcos
            ang_rad = abs(float(data.qpos[lever_qadr]))
            if ang_rad > max_lever_rad:
                max_lever_rad = ang_rad
            crush = 0.0
            for cid in range(int(data.ncon)):
                con = data.contact[cid]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 == plunger_gid and g2 == fruit_gid) or (
                    g2 == plunger_gid and g1 == fruit_gid
                ):
                    fbuf.fill(0.0)
                    mujoco.mj_contactForce(model, data, cid, fbuf)
                    crush += abs(float(fbuf[0]))
                elif g1 == plunger_gid or g2 == plunger_gid:
                    ob = int(model.geom_bodyid[g2 if g1 == plunger_gid else g1])
                    if ob in all_hand_bids and float(con.dist) < -0.008:
                        pinches += 1
            if crush > max_crush_n:
                max_crush_n = crush
            if in_cup and crush > float(fjq.CRUSH_FORCE_THRESHOLD_N):
                juice_ml = min(
                    float(fjq.MAX_CITRUS_YIELD_ML),
                    juice_ml
                    + float(fjq.YIELD_ML_PER_NS)
                    * (crush - float(fjq.CRUSH_FORCE_THRESHOLD_N))
                    * dt_sub,
                )
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    passed = bool(
        rig_sum["nan_free"]
        and fruit_loaded
        and juice_ml >= 30.0
        and max_lever_rad >= 0.48
        and min_base_upright_cos >= 0.96
        and pinches == 0
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and rig_sum["non_rubber_floor_contacts"] == 0
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
        and end_tilt <= 16.0
    )
    return _pack_clip_record(
        clip_id="fruit_juicing_gru",
        title="Whole-Citrus Fruit Juicing & Toggle-Cam Press (Promoted Zero-QP Hier GRU)",
        milestone="M32",
        task_family="domestic",
        venue_tag="habitat_kitchen",
        controller_type="neural_hierarchical_gru",
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "handoff_step": int(pol.get("handoff_step", 1070)),
            "fruit_loaded_in_cup": bool(fruit_loaded),
            "juice_yield_ml": round(float(juice_ml), 2),
            "max_crush_force_n": round(float(max_crush_n), 2),
            "max_lever_rad": round(float(max_lever_rad), 4),
            "max_lever_angle_deg": round(float(math.degrees(max_lever_rad)), 2),
            "min_base_upright_cos": round(float(min_base_upright_cos), 5),
            "finger_pinch_penetrations": int(pinches),
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "non_rubber_floor_contacts": int(rig_sum["non_rubber_floor_contacts"]),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_pancake_cooking_gru(num_frames: int) -> dict[str, Any]:
    import mujoco
    import numpy as np

    from rl import neural_obs, recurrent_actor as ra
    from tools.anthro import (
        compose_anthro_scene,
        pancake_cooking_qp as pcq,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    pol_rel = "robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json"
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    spec, _ = pcq.build_pancake_cooking_scene_spec(rig_config=cfg, lod="lod0", covering="none")
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)
    obs_builder = neural_obs.PancakeObsBuilder(
        model, data, flip_target="plate", total_steps=1150
    )
    obs_builder.reset(model, data)

    prop_names = ["pancake_disc", "batter_ladle", "kitchen_spatula"]
    prop_bids = [int(model.body(n).id) for n in prop_names]
    pelvis_id = int(model.body("pelvis").id)
    pancake_bid = int(model.body(pcq.PANCAKE_BODY_NAME).id)
    hot_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pcq.GRIDDLE_HOT_GEOM))
    hand_arm_bids = frozenset(
        int(model.body(nm).id)
        for nm in (
            list(wqp.HAND_COLLISION_BODIES_L)
            + list(wqp.HAND_COLLISION_BODIES_R)
            + ["radius_l", "ulna_l", "radius_r", "ulna_r"]
        )
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
    )
    px, py = pcq.PLATE_CENTER_XY

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = int(obs_builder.total_steps)
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []
    hot_contacts = 0
    floor_drop = False

    for k in range(total_steps):
        obs = obs_builder.build(model, data, monitor, k)
        u = np.clip(
            np.asarray(ra.step_any_policy_numpy(compiled, obs), dtype=np.float64),
            0.0,
            1.0,
        )
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
            if (
                float(data.body(pancake_bid).xpos[2])
                < compose_anthro_scene.WORKBENCH_SURFACE_Z - 0.10
            ):
                floor_drop = True
            for cid in range(int(data.ncon)):
                con = data.contact[cid]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 == hot_gid or g2 == hot_gid:
                    ob = int(model.geom_bodyid[g2 if g1 == hot_gid else g1])
                    if ob in hand_arm_bids:
                        hot_contacts += 1
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    pk_xyz = data.body(pancake_bid).xpos
    up_cos = float(data.body(pancake_bid).xmat[8])
    on_plate = bool(
        math.hypot(float(pk_xyz[0]) - px, float(pk_xyz[1]) - py) <= 0.138
        and abs(float(pk_xyz[2]) - (pcq.PLATE_SURFACE_Z + pcq.PANCAKE_HALF_H_M)) <= 0.025
    )
    passed = bool(
        rig_sum["nan_free"]
        and on_plate
        and up_cos <= -0.95
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and rig_sum["non_rubber_floor_contacts"] == 0
        and hot_contacts == 0
        and not floor_drop
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
        and end_tilt <= 16.0
    )
    return _pack_clip_record(
        clip_id="pancake_cooking_gru",
        title="Pancake Cooking & 180-deg Spatula Flip (Promoted Zero-QP Recurrent GRU)",
        milestone="M31",
        task_family="domestic",
        venue_tag="habitat_kitchen",
        controller_type="neural_decoupled_gru",
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "end_on_plate": on_plate,
            "end_pancake_up_cos": round(float(up_cos), 4),
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "non_rubber_floor_contacts": int(rig_sum["non_rubber_floor_contacts"]),
            "hot_zone_hand_contacts": int(hot_contacts),
            "floor_drop": bool(floor_drop),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_laundry_handling_gru(num_frames: int) -> dict[str, Any]:
    import mujoco

    from rl import neural_obs, recurrent_actor as ra
    from tools.anthro import (
        laundry_handling_qp as lhq,
        safety_harness_rig as shr,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    pol_rel = "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json"
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    cfg = shr.SafetyHarnessConfig(
        enable_tether=True,
        tether_slack_m=0.28,
        enable_racket_anchor=False,
        court_protection=True,
        court_covering="elastomer_rubber",
    )
    spec, _ = lhq.build_laundry_handling_scene_spec(
        rig_config=cfg, garment_tier="hinged_garment", lod="lod0", covering="none"
    )
    model = spec.compile()
    shr.apply_safety_rig_runtime(model, cfg)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    monitor = shr.SafetyRigMonitor(model, cfg)
    monitor.sample_substep(model, data)

    obs_builder = neural_obs.LaundryObsBuilder(
        model, data, garment_tier="hinged_garment", total_steps=1120
    )
    pelvis_id = int(model.body("pelvis").id)
    panel_bids = obs_builder.panel_bids
    init_area = obs_builder.init_area

    prop_names = ["board_left_wing", "board_front_right_wing", str(lhq.GARMENT_PANEL_BODIES[0])]
    prop_bids = [int(model.body(n).id) for n in prop_names]

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = int(obs_builder.total_steps)
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []
    min_ratio = 1.0
    cur_gm = dict(obs_builder.last_gm)

    for k in range(total_steps):
        obs = obs_builder.build(model, data, monitor, k)
        u = ra.step_any_policy_numpy(compiled, obs)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            monitor.sample_substep(model, data)
        cur_gm = lhq._measure_garment_geometry(
            model, data, garment_tier="hinged_garment", panel_bids=panel_bids
        )
        ratio = float(cur_gm["area_m2"]) / init_area
        if ratio < min_ratio:
            min_ratio = ratio
        if k in sample_set:
            _capture_sample(model, data, prop_bids, qpos_seq, prop_pos_seq, prop_quat_seq)

    rig_sum = monitor.summary()
    end_tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
    in_bask = float(cur_gm["in_basket_fraction"])
    passed = bool(
        rig_sum["nan_free"]
        and in_bask >= 0.90
        and min_ratio <= 0.60
        and rig_sum["tether_peak_tension_n"] <= 1e-6
        and (rig_sum["min_pelvis_z_m"] or 0.0) >= 0.80
    )
    return _pack_clip_record(
        clip_id="laundry_handling_gru",
        title="Laundry Two-Fold & Basket Deposit (Promoted Zero-QP Recurrent GRU)",
        milestone="M24",
        task_family="domestic",
        venue_tag="habitat_utility",
        controller_type="neural_decoupled_gru",
        policy_relpath=pol_rel,
        covering="elastomer_rubber",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=prop_names,
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "garment_tier": "hinged_garment",
            "min_folded_area_ratio": round(min_ratio, 4),
            "in_basket_fraction": round(in_bask, 4),
            "tether_peak_tension_n": round(float(rig_sum["tether_peak_tension_n"]), 3),
            "min_pelvis_z_m": round(float(rig_sum["min_pelvis_z_m"] or 0.0), 4),
            "end_pelvis_tilt_deg": round(float(end_tilt), 2),
        },
    )


def _record_bipedal_step_gru(num_frames: int) -> dict[str, Any]:
    import mujoco
    import numpy as np

    from rl import neural_obs, recurrent_actor as ra
    from rl.export_policy import DEFAULT_PHYSICS_XML_PATH
    from rl.reference_gait import (
        DEFAULT_RIG_MANIFEST_PATH,
        build_standing_qpos,
        load_rig_manifest,
    )
    from tools.anthro import stand_balance_qp as sbq, workbench_reach_qp as wqp

    pol_rel = "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json"
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_PHYSICS_XML_PATH))
    data = mujoco.MjData(model)
    rig_manifest = load_rig_manifest(DEFAULT_RIG_MANIFEST_PATH)
    standing_qpos = np.asarray(build_standing_qpos(rig_manifest), dtype=np.float64)
    mujoco.mj_resetData(model, data)
    data.qpos[:ANTHRO_NQ] = standing_qpos
    data.qvel[:] = 0.0
    data.act[: wqp.ANTHRO_NU] = 0.05
    data.ctrl[: wqp.ANTHRO_NU] = 0.05
    mujoco.mj_forward(model, data)

    obs_builder = neural_obs.BipedalObsBuilder(
        model, data, gait_period_s=7.2, frame_skip=5, total_steps=720
    )
    pelvis_id = int(model.body("pelvis").id)
    pel_y0 = float(data.body(pelvis_id).xpos[1])

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = int(obs_builder.total_steps)
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []
    min_pz = math.inf
    max_tilt = 0.0
    all_finite = True

    for k in range(total_steps):
        obs = obs_builder.build(model, data, None, k)
        u = ra.step_any_policy_numpy(compiled, obs)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            if not wqp.pick_place_state_is_finite(data):
                all_finite = False
                break
        if not all_finite:
            break
        pz = float(data.body(pelvis_id).xpos[2])
        tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        min_pz = min(min_pz, pz)
        max_tilt = max(max_tilt, tilt)
        if k in sample_set:
            _capture_sample(model, data, [], qpos_seq, prop_pos_seq, prop_quat_seq)

    fwd_m = pel_y0 - float(data.body(pelvis_id).xpos[1])
    passed = bool(
        all_finite
        and len(qpos_seq) == int(num_frames)
        and min_pz >= 0.80
        and max_tilt <= 20.0
        and fwd_m >= 0.15
    )
    return _pack_clip_record(
        clip_id="bipedal_step_gru",
        title="Bipedal 7.2s Gait Cycle (Promoted Zero-QP Recurrent GRU)",
        milestone="M25",
        task_family="locomotion",
        venue_tag="flat_walkway",
        controller_type="neural_decoupled_gru",
        policy_relpath=pol_rel,
        covering="none",
        gravity_g=1.0,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=[],
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "survival_s": round(total_steps * step_dt, 2),
            "forward_progress_m": round(float(fwd_m), 4),
            "min_pelvis_z_m": round(float(min_pz), 4),
            "max_pelvis_tilt_deg": round(float(max_tilt), 2),
        },
    )


def _record_bipedal_step_mars_gru(num_frames: int) -> dict[str, Any]:
    import mujoco
    import numpy as np

    from rl import neural_obs, recurrent_actor as ra
    from rl.export_policy import DEFAULT_PHYSICS_XML_PATH
    from rl.reference_gait import (
        DEFAULT_RIG_MANIFEST_PATH,
        build_standing_qpos,
        load_rig_manifest,
    )
    from tools.anthro import (
        env_covering_suite as ecs,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    pol_rel = "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json"
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_PHYSICS_XML_PATH))
    ecs.apply_non_bio_covering_and_gravity(model, covering="none", gravity_g=0.378)
    data = mujoco.MjData(model)
    rig_manifest = load_rig_manifest(DEFAULT_RIG_MANIFEST_PATH)
    standing_qpos = np.asarray(build_standing_qpos(rig_manifest), dtype=np.float64)
    mujoco.mj_resetData(model, data)
    data.qpos[:ANTHRO_NQ] = standing_qpos
    data.qvel[:] = 0.0
    data.act[: wqp.ANTHRO_NU] = 0.05
    data.ctrl[: wqp.ANTHRO_NU] = 0.05
    mujoco.mj_forward(model, data)

    obs_builder = neural_obs.BipedalObsBuilder(
        model, data, gait_period_s=7.2, frame_skip=5, total_steps=720
    )
    pelvis_id = int(model.body("pelvis").id)
    pel_y0 = float(data.body(pelvis_id).xpos[1])

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = int(obs_builder.total_steps)
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []
    min_pz = math.inf
    max_tilt = 0.0
    all_finite = True

    for k in range(total_steps):
        obs = obs_builder.build(model, data, None, k)
        u = ra.step_any_policy_numpy(compiled, obs)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            if not wqp.pick_place_state_is_finite(data):
                all_finite = False
                break
        if not all_finite:
            break
        pz = float(data.body(pelvis_id).xpos[2])
        tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        min_pz = min(min_pz, pz)
        max_tilt = max(max_tilt, tilt)
        if k in sample_set:
            _capture_sample(model, data, [], qpos_seq, prop_pos_seq, prop_quat_seq)

    fwd_m = pel_y0 - float(data.body(pelvis_id).xpos[1])
    passed = bool(
        all_finite
        and len(qpos_seq) == int(num_frames)
        and min_pz >= 0.80
        and max_tilt <= 20.0
        and fwd_m >= 0.15
    )
    return _pack_clip_record(
        clip_id="bipedal_step_mars_gru",
        title="Martian 0.378 g 7.2s Gait Cycle (Promoted Zero-QP Recurrent GRU)",
        milestone="M27",
        task_family="locomotion",
        venue_tag="martian_regolith_walkway",
        controller_type="neural_decoupled_gru",
        policy_relpath=pol_rel,
        covering="none",
        gravity_g=0.378,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=[],
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "survival_s": round(total_steps * step_dt, 2),
            "forward_progress_m": round(float(fwd_m), 4),
            "min_pelvis_z_m": round(float(min_pz), 4),
            "max_pelvis_tilt_deg": round(float(max_tilt), 2),
        },
    )


def _record_bipedal_step_moon_gru(num_frames: int) -> dict[str, Any]:
    import mujoco
    import numpy as np

    from rl import neural_obs, recurrent_actor as ra
    from rl.export_policy import DEFAULT_PHYSICS_XML_PATH
    from rl.reference_gait import (
        DEFAULT_RIG_MANIFEST_PATH,
        build_standing_qpos,
        load_rig_manifest,
    )
    from tools.anthro import (
        env_covering_suite as ecs,
        stand_balance_qp as sbq,
        workbench_reach_qp as wqp,
    )

    pol_rel = "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json"
    pol = json.loads((REPO_ROOT / pol_rel).read_text(encoding="ascii"))
    compiled = ra.compile_any_policy_numpy(pol)
    ra.reset_any_policy_numpy(compiled)

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_PHYSICS_XML_PATH))
    ecs.apply_non_bio_covering_and_gravity(model, covering="none", gravity_g=0.165)
    data = mujoco.MjData(model)
    rig_manifest = load_rig_manifest(DEFAULT_RIG_MANIFEST_PATH)
    standing_qpos = np.asarray(build_standing_qpos(rig_manifest), dtype=np.float64)
    mujoco.mj_resetData(model, data)
    data.qpos[:ANTHRO_NQ] = standing_qpos
    data.qvel[:] = 0.0
    data.act[: wqp.ANTHRO_NU] = 0.05
    data.ctrl[: wqp.ANTHRO_NU] = 0.05
    mujoco.mj_forward(model, data)

    obs_builder = neural_obs.BipedalObsBuilder(
        model, data, gait_period_s=7.2, frame_skip=5, total_steps=720
    )
    pelvis_id = int(model.body("pelvis").id)
    pel_y0 = float(data.body(pelvis_id).xpos[1])

    frame_skip = 5
    step_dt = float(model.opt.timestep) * frame_skip
    total_steps = int(obs_builder.total_steps)
    sample_set = set(_select_sample_indices(total_steps, num_frames))

    qpos_seq: list[list[float]] = []
    prop_pos_seq: list[list[list[float]]] = []
    prop_quat_seq: list[list[list[float]]] = []
    min_pz = math.inf
    max_tilt = 0.0
    all_finite = True

    for k in range(total_steps):
        obs = obs_builder.build(model, data, None, k)
        u = ra.step_any_policy_numpy(compiled, obs)
        data.ctrl[: wqp.ANTHRO_NU] = u[: wqp.ANTHRO_NU]
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            if not wqp.pick_place_state_is_finite(data):
                all_finite = False
                break
        if not all_finite:
            break
        pz = float(data.body(pelvis_id).xpos[2])
        tilt = sbq.compute_pelvis_tilt_deg(data, pelvis_id)
        min_pz = min(min_pz, pz)
        max_tilt = max(max_tilt, tilt)
        if k in sample_set:
            _capture_sample(model, data, [], qpos_seq, prop_pos_seq, prop_quat_seq)

    fwd_m = pel_y0 - float(data.body(pelvis_id).xpos[1])
    passed = bool(
        all_finite
        and len(qpos_seq) == int(num_frames)
        and min_pz >= 0.80
        and max_tilt <= 20.0
        and fwd_m >= 0.10
    )
    return _pack_clip_record(
        clip_id="bipedal_step_moon_gru",
        title="Lunar 0.165 g 7.2s Gait Cycle (Promoted Zero-QP Recurrent GRU)",
        milestone="M26",
        task_family="locomotion",
        venue_tag="lunar_regolith_walkway",
        controller_type="neural_decoupled_gru",
        policy_relpath=pol_rel,
        covering="none",
        gravity_g=0.165,
        duration_s=total_steps * step_dt,
        qpos_seq=qpos_seq,
        prop_names=[],
        prop_pos_seq=prop_pos_seq,
        prop_quat_seq=prop_quat_seq,
        metrics={
            "passed": passed,
            "survival_s": round(total_steps * step_dt, 2),
            "forward_progress_m": round(float(fwd_m), 4),
            "min_pelvis_z_m": round(float(min_pz), 4),
            "max_pelvis_tilt_deg": round(float(max_tilt), 2),
        },
    )


def _get_canonical_joint_names() -> list[str]:
    from tools.anthro import compose_anthro_scene

    m = compose_anthro_scene.build_anthro_visual_spec(
        lod="lod0",
        include_workbench=False,
        include_tote=False,
        include_prop=False,
        pelvis_weld_stand=False,
    ).compile()
    if int(m.nq) != ANTHRO_NQ:
        raise RuntimeError(f"Expected canonical nq={ANTHRO_NQ}, got {m.nq}")
    return [str(m.joint(i).name) for i in range(int(m.njnt))]


def export_showcase_clips_bundle(
    *,
    out_path: Path = DEFAULT_SHOWCASE_PATH,
    frames_per_clip: int = DEFAULT_FRAMES_PER_CLIP,
    prefer_promoted_neural: bool = True,
) -> dict[str, Any]:
    """Record all 17 M21-M36 floating-base showcase clips and write validated ASCII JSON."""
    _ = prefer_promoted_neural
    clips = [
        _record_bipedal_step_gru(frames_per_clip),
        _record_bipedal_step_mars_gru(frames_per_clip),
        _record_bipedal_step_moon_gru(frames_per_clip),
        _record_soccer_goalie_save(frames_per_clip),
        _record_tennis_rally_return(frames_per_clip),
        _record_tennis_rally_gru(frames_per_clip),
        _record_fruit_juicing_press(frames_per_clip),
        _record_fruit_juicing_gru(frames_per_clip),
        _record_pancake_cooking_flip(frames_per_clip, neural_policy_relpath=None),
        _record_pancake_cooking_gru(frames_per_clip),
        _record_laundry_handling_fold(frames_per_clip, neural_policy_relpath=None),
        _record_laundry_handling_gru(frames_per_clip),
        _record_modular_plastic_assembly(frames_per_clip, neural_policy_relpath=None),
        _record_modular_plastic_assembly_gru(frames_per_clip),
        _record_modular_plastic_assembly_mars_gru(frames_per_clip),
        _record_sapling_planting_tamp(frames_per_clip, neural_policy_relpath=None),
        _record_sapling_planting_gru(frames_per_clip),
    ]

    bundle: dict[str, Any] = {
        "schema": SHOWCASE_CLIPS_SCHEMA,
        "robot_id": "anthro-01",
        "simulation_only": True,
        "physical_operation_authorized": False,
        "manufacturing_release": False,
        "protective_functions_qualified": False,
        "wood_used": False,
        "bioprinted_skin_used": False,
        "blocking_gaps_status": "BG-001..015 UNRESOLVED",
        "source_credits": {
            "anatomy_base": "MyoHub/myo_sim 0.2.5 (Apache-2.0)",
            "physics_engine": "MuJoCo 4.1.0",
        },
        "max_bundle_bytes": MAX_BUNDLE_BYTES,
        "qpos_dim": ANTHRO_NQ,
        "joint_names": _get_canonical_joint_names(),
        "clips": clips,
    }

    raw_text = json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    raw_bytes = raw_text.encode("ascii")
    summary = validate_showcase_clips_bundle(
        bundle, raw_bytes=len(raw_bytes), raw_text=raw_text
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw_bytes)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export or validate compact <= 250 KiB M21-M36 showcase motion clips."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Record and export all 17 showcase clips.")
    p_exp.add_argument("--out", type=Path, default=DEFAULT_SHOWCASE_PATH)
    p_exp.add_argument("--frames-per-clip", type=int, default=DEFAULT_FRAMES_PER_CLIP)
    p_exp.add_argument(
        "--qp-only",
        action="store_true",
        help="Legacy compatibility flag (no-op: exports all 17 promoted neural and QP reference clips).",
    )

    p_val = sub.add_parser("validate", help="Pure-stdlib validate a showcase motion-clips JSON.")
    p_val.add_argument("--path", type=Path, default=DEFAULT_SHOWCASE_PATH)

    args = parser.parse_args(argv)
    if args.cmd == "export":
        summary = export_showcase_clips_bundle(
            out_path=args.out,
            frames_per_clip=int(args.frames_per_clip),
            prefer_promoted_neural=not bool(args.qp_only),
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if all(c["passed"] for c in summary["clips"].values()) else 1

    raw_bytes = args.path.read_bytes()
    raw_text = raw_bytes.decode("ascii")
    bundle = json.loads(raw_text)
    summary = validate_showcase_clips_bundle(
        bundle, raw_bytes=len(raw_bytes), raw_text=raw_text
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
