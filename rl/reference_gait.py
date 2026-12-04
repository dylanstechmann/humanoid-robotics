"""Deterministic normative motion and gait reference generator for Anthro-01.

Pure Python standard-library implementation backed directly by
``robots/anthro-01/model/rig-manifest.json`` (derived from ``myo-sim==0.2.5``
``myofullbody``). Produces smooth, periodic, joint-limit-respecting, and
polynomial-coupling-consistent ``qpos`` vectors (length 129) for:

- ``stand_neutral``: upright anatomical standing posture
- ``idle_breathing``: subtle periodic thoracic/lumbar breathing and micro-sway
- ``walk``: normative bilateral opposite-phase sagittal gait cycle
- ``work_reach``: dual-arm workbench reaching and manipulation cycle

All four hand postures from ``rig-manifest.json`` (``open``, ``power_grasp``,
``pinch``, ``point``) are supported and applied cleanly alongside every clip.

CLI usage::

    python3 rl/reference_gait.py --export-json /tmp/anthro_reference_clips.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RIG_MANIFEST_PATH = (
    REPO_ROOT / "robots" / "anthro-01" / "model" / "rig-manifest.json"
)

CLIP_NAMES: tuple[str, ...] = (
    "stand_neutral",
    "idle_breathing",
    "walk",
    "work_reach",
)

HAND_POSTURE_NAMES: tuple[str, ...] = (
    "open",
    "power_grasp",
    "pinch",
    "point",
)

CLIP_METADATA: dict[str, dict[str, Any]] = {
    "stand_neutral": {
        "cycle_seconds": 1.0,
        "loop": True,
        "default_hand_posture": "open",
        "description": "Upright neutral standing posture matching MyoSim standing reference.",
    },
    "idle_breathing": {
        "cycle_seconds": 4.0,
        "loop": True,
        "default_hand_posture": "open",
        "description": "Subtle periodic lumbar/thoracic breathing with gentle weight micro-sway.",
    },
    "walk": {
        "cycle_seconds": 1.2,
        "loop": True,
        "default_hand_posture": "open",
        "description": (
            "Normative bilateral opposite-phase sagittal gait cycle with stance knee yield, "
            "swing clearance, ankle rocker, pelvis bob/rotation, and contralateral arm swing."
        ),
    },
    "work_reach": {
        "cycle_seconds": 3.0,
        "loop": True,
        "default_hand_posture": "power_grasp",
        "description": "Balanced dual-arm workbench reaching and manipulation cycle.",
    },
}


def load_rig_manifest(path: Path | str | None = None) -> dict[str, Any]:
    """Load and return the parsed Anthro-01 ``rig-manifest.json`` dictionary."""
    manifest_path = Path(path) if path is not None else DEFAULT_RIG_MANIFEST_PATH
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("schema") != "humanoid-robotics/anthro-rig/1":
        raise ValueError(
            f"Unexpected rig manifest schema: {data.get('schema')!r}"
        )
    return data


def _joint_index_by_name(rig_manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {j["name"]: j for j in rig_manifest["joints"]}


def _driven_qpos_indices(rig_manifest: dict[str, Any]) -> set[int]:
    return {
        int(eq["driven_qposadr"])
        for eq in rig_manifest["equality_couplings"]
        if eq.get("active", True)
    }


def _quat_mul(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _quat_from_euler_xyz(
    roll_x: float, pitch_y: float, yaw_z: float
) -> tuple[float, float, float, float]:
    """Build unit scalar-first quaternion [w, x, y, z] from intrinsic Z-Y-X angles."""
    cx = math.cos(0.5 * roll_x)
    sx = math.sin(0.5 * roll_x)
    cy = math.cos(0.5 * pitch_y)
    sy = math.sin(0.5 * pitch_y)
    cz = math.cos(0.5 * yaw_z)
    sz = math.sin(0.5 * yaw_z)

    qz = (cz, 0.0, 0.0, sz)
    qy = (cy, 0.0, sy, 0.0)
    qx = (cx, sx, 0.0, 0.0)
    w, x, y, z = _quat_mul(_quat_mul(qz, qy), qx)
    mag = math.sqrt(w * w + x * x + y * y + z * z)
    if mag < 1e-15:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / mag, x / mag, y / mag, z / mag)


def _periodic_bump(phase: float, center: float, sharpness: float) -> float:
    """Smooth C-infinity periodic bump on [0, 1) peaking at 1.0 at ``center``."""
    return math.exp(sharpness * (math.cos(2.0 * math.pi * (phase - center)) - 1.0))


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def build_standing_qpos(rig_manifest: dict[str, Any]) -> list[float]:
    """Construct the baseline upright standing ``qpos`` vector (length 129)."""
    nq = int(rig_manifest["model_summary"]["nq"])
    qpos = [0.0] * nq

    for joint in rig_manifest["joints"]:
        adr = int(joint["qposadr"])
        q0 = joint.get("qpos0", 0.0)
        if joint["type"] == "free":
            if isinstance(q0, list) and len(q0) == 7:
                for idx in range(7):
                    qpos[adr + idx] = float(q0[idx])
            else:
                qpos[adr + 3] = 1.0
        else:
            qpos[adr] = float(q0)

    standing = rig_manifest["standing_posture"]
    qpos[2] = float(standing["root_z"])

    joint_by_name = _joint_index_by_name(rig_manifest)
    for jname, val in standing["joints"].items():
        if jname not in joint_by_name:
            raise KeyError(f"Standing posture references unknown joint {jname!r}")
        adr = int(joint_by_name[jname]["qposadr"])
        qpos[adr] = float(val)

    return apply_equality_couplings(rig_manifest, qpos)


def apply_equality_couplings(
    rig_manifest: dict[str, Any],
    qpos: list[float],
    clamp_limits: bool = True,
) -> list[float]:
    """Clamp independent joints to declared limits and solve all 51 couplings.

    Evaluates every active ``mjEQ_JOINT`` polynomial constraint from
    ``rig_manifest["equality_couplings"]``:

        y = y0 + c0 + dx * (c1 + dx * (c2 + dx * (c3 + dx * c4)))
        where dx = x - x0 (or dx = 0 when ``driver_qposadr`` is None).
    """
    out = [float(v) for v in qpos]
    driven_adrs = _driven_qpos_indices(rig_manifest)

    if clamp_limits:
        for joint in rig_manifest["joints"]:
            if joint["type"] == "free" or not joint.get("limited", False):
                continue
            adr = int(joint["qposadr"])
            if adr in driven_adrs:
                continue
            lo, hi = float(joint["range"][0]), float(joint["range"][1])
            out[adr] = _clamp(out[adr], lo, hi)

    # Normalize root quaternion to unit length.
    qw, qx, qy, qz = out[3], out[4], out[5], out[6]
    qmag = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if qmag < 1e-15:
        out[3], out[4], out[5], out[6] = 1.0, 0.0, 0.0, 0.0
    else:
        out[3] = qw / qmag
        out[4] = qx / qmag
        out[5] = qy / qmag
        out[6] = qz / qmag

    for eq in rig_manifest["equality_couplings"]:
        if not eq.get("active", True):
            continue
        c0, c1, c2, c3, c4 = (float(c) for c in eq["polycoef"])
        driven_adr = int(eq["driven_qposadr"])
        y0 = float(eq["driven_qpos0"])
        if eq["driver_qposadr"] is None:
            computed_y = y0 + c0
        else:
            driver_adr = int(eq["driver_qposadr"])
            x = out[driver_adr]
            x0 = float(eq["driver_qpos0"])
            dx = x - x0
            computed_y = y0 + c0 + dx * (c1 + dx * (c2 + dx * (c3 + dx * c4)))
        out[driven_adr] = computed_y

    return out


def apply_hand_posture(
    rig_manifest: dict[str, Any],
    qpos: list[float],
    hand_posture: str | None,
) -> list[float]:
    """Overlay a named hand posture from ``rig_manifest["hand_postures"]``."""
    if hand_posture is None:
        return [float(v) for v in qpos]
    postures = rig_manifest["hand_postures"]
    if hand_posture not in postures:
        valid = ", ".join(sorted(postures.keys()))
        raise ValueError(
            f"Unknown hand posture {hand_posture!r}; expected one of: {valid}"
        )
    out = [float(v) for v in qpos]
    joint_by_name = _joint_index_by_name(rig_manifest)
    for jname, val in postures[hand_posture].items():
        if jname not in joint_by_name:
            raise KeyError(f"Hand posture {hand_posture!r} references unknown joint {jname!r}")
        adr = int(joint_by_name[jname]["qposadr"])
        out[adr] = float(val)
    return out


def _set_joint(
    qpos: list[float],
    joint_by_name: dict[str, dict[str, Any]],
    name: str,
    value: float,
) -> None:
    joint = joint_by_name[name]
    adr = int(joint["qposadr"])
    if joint.get("limited", False):
        lo, hi = float(joint["range"][0]), float(joint["range"][1])
        value = _clamp(value, lo, hi)
    qpos[adr] = float(value)


def _apply_idle_breathing(
    qpos: list[float],
    joint_by_name: dict[str, dict[str, Any]],
    phase: float,
) -> None:
    theta = 2.0 * math.pi * phase
    s1 = math.sin(theta)
    c1 = math.cos(theta)
    breath = 0.5 * (1.0 - c1)  # smooth 0 -> 1 -> 0 inhale/exhale envelope

    # Subtle vertical breathing settle and gentle lateral weight shift.
    qpos[0] += 0.004 * s1
    qpos[2] -= 0.0025 * breath
    qw, qx, qy, qz = _quat_from_euler_xyz(
        roll_x=-0.008 * breath,
        pitch_y=0.006 * s1,
        yaw_z=0.008 * s1,
    )
    qpos[3], qpos[4], qpos[5], qpos[6] = qw, qx, qy, qz

    # Thoracic/lumbar breathing expansion (flex_extension > 0 extends upright).
    _set_joint(qpos, joint_by_name, "flex_extension", 0.022 * breath)
    _set_joint(qpos, joint_by_name, "lat_bending", 0.012 * s1)
    _set_joint(qpos, joint_by_name, "axial_rotation", 0.010 * s1)

    # Relaxed bilateral knee softness and counterbalancing ankle dorsiflexion.
    knee_val = 0.035 + 0.010 * breath
    ankle_val = 0.012 + 0.008 * breath
    for side in ("r", "l"):
        _set_joint(qpos, joint_by_name, f"knee_angle_{side}", knee_val)
        _set_joint(qpos, joint_by_name, f"ankle_angle_{side}", ankle_val)
        _set_joint(qpos, joint_by_name, f"hip_flexion_{side}", 0.018 * breath)
        _set_joint(qpos, joint_by_name, f"shoulder_elv_{side}", 0.105 + 0.018 * breath)
        _set_joint(qpos, joint_by_name, f"elv_angle_{side}", 0.12)
        _set_joint(qpos, joint_by_name, f"elbow_flexion_{side}", 0.14 + 0.020 * breath)


def _apply_walk_cycle(
    qpos: list[float],
    joint_by_name: dict[str, dict[str, Any]],
    phase: float,
) -> None:
    """Apply normative bilateral sagittal gait kinematics for ``phase in [0, 1)``.

    Anthro-01 coordinate conventions verified against MuJoCo 4.1.0:
    - Forward heading is world ``-Y``; left is ``+X``; up is ``+Z``.
    - ``hip_flexion_{r,l} > 0`` swings leg forward (anterior flexion).
    - ``knee_angle_{r,l} >= 0`` flexes knee backward and lifts foot.
    - ``ankle_angle_{r,l} > 0`` dorsiflexes (lifts toes); ``< 0`` plantarflexes.
    - ``elv_angle_{r,l} > 0`` selects anterior flexion plane; ``< 0`` posterior
      extension plane; ``shoulder_elv_{r,l} >= 0`` elevates humerus in that plane.
    - ``flex_extension < 0`` leans torso forward; ``axial_rotation > 0`` advances
      right shoulder forward (counter-rotating left).
    """
    p_r = phase % 1.0
    p_l = (phase + 0.5) % 1.0
    theta = 2.0 * math.pi * p_r

    # Pelvis vertical bob (double frequency: peaks in mid-stance p=0.25, 0.75),
    # lateral shift over stance leg (-X at p=0.25 right stance), anterior tilt
    # (+X rot leans toward -Y), pelvic obliquity, and axial yaw (+Z advances
    # right hip at -X toward -Y).
    qpos[0] -= 0.016 * math.sin(theta)
    qpos[2] += 0.006 - 0.014 * math.cos(2.0 * theta)
    pelvis_pitch = 0.035 - 0.014 * math.cos(2.0 * theta)
    pelvis_roll = 0.030 * math.sin(theta)
    pelvis_yaw = 0.055 * math.cos(theta)
    qw, qx, qy, qz = _quat_from_euler_xyz(pelvis_pitch, pelvis_roll, pelvis_yaw)
    qpos[3], qpos[4], qpos[5], qpos[6] = qw, qx, qy, qz

    # Counter-rotating torso and lateral counter-bend to stabilize head/shoulders.
    _set_joint(qpos, joint_by_name, "flex_extension", -0.045 + 0.015 * math.cos(2.0 * theta))
    _set_joint(qpos, joint_by_name, "lat_bending", 0.028 * math.sin(theta))
    _set_joint(qpos, joint_by_name, "axial_rotation", -0.095 * math.cos(theta))

    # Bilateral lower-limb gait curves (right phase = p_r, left phase = p_l).
    for side, p_leg in (("r", p_r), ("l", p_l)):
        phi = 2.0 * math.pi * p_leg

        # Hip sagittal flexion/extension: +0.42 rad near heel strike (p=0),
        # smoothly extending to -0.17 rad at pre-swing (p=0.5).
        hip_flex = (
            0.10
            + 0.29 * math.cos(phi - 0.12)
            + 0.04 * math.cos(2.0 * phi - 0.30)
        )
        hip_add = 0.038 * math.sin(phi)
        hip_rot = 0.035 * math.cos(phi)

        # Double-peaked normative knee flexion (strictly in [0.06, 0.73] rad):
        # stance yield (~0.24 rad at p=0.14) and swing clearance (~0.72 rad at p=0.72),
        # staying strictly inside both knee and coupled patella/tibia joint limits.
        knee_flex = (
            0.06
            + 0.18 * _periodic_bump(p_leg, 0.14, 4.5)
            + 0.66 * _periodic_bump(p_leg, 0.72, 3.5)
        )

        # Normative ankle rocker: heel strike plantarflexion, mid-stance dorsiflexion,
        # push-off plantarflexion (preserving trailing-toe clearance), and swing
        # clearance dorsiflexion.
        ankle = (
            0.015
            - 0.085 * _periodic_bump(p_leg, 0.07, 6.0)
            + 0.160 * _periodic_bump(p_leg, 0.42, 3.5)
            - 0.180 * _periodic_bump(p_leg, 0.64, 6.0)
            + 0.075 * _periodic_bump(p_leg, 0.85, 4.0)
        )

        # Toe dorsiflexion during terminal-stance push-off.
        mtp = 0.14 * _periodic_bump(p_leg, 0.55, 6.0)

        _set_joint(qpos, joint_by_name, f"hip_flexion_{side}", hip_flex)
        _set_joint(qpos, joint_by_name, f"hip_adduction_{side}", hip_add)
        _set_joint(qpos, joint_by_name, f"hip_rotation_{side}", hip_rot)
        _set_joint(qpos, joint_by_name, f"knee_angle_{side}", knee_flex)
        _set_joint(qpos, joint_by_name, f"ankle_angle_{side}", ankle)
        _set_joint(qpos, joint_by_name, f"mtp_angle_{side}", mtp)

    # Contralateral upper-limb arm swing: right arm swings forward with left leg.
    for side, p_arm in (("r", p_l), ("l", p_r)):
        swing = math.cos(2.0 * math.pi * p_arm)
        elv_plane = 1.38 * math.tanh(2.5 * swing)
        shoulder_elv = 0.08 + 0.22 * math.sqrt(swing * swing + 0.04) + 0.05 * swing
        elbow_flex = 0.30 + 0.20 * swing
        shoulder_rot = 0.08 * swing

        _set_joint(qpos, joint_by_name, f"elv_angle_{side}", elv_plane)
        _set_joint(qpos, joint_by_name, f"shoulder_elv_{side}", shoulder_elv)
        _set_joint(qpos, joint_by_name, f"shoulder_rot_{side}", shoulder_rot)
        _set_joint(qpos, joint_by_name, f"elbow_flexion_{side}", elbow_flex)
        _set_joint(qpos, joint_by_name, f"pro_sup_{side}", 0.15)


def _apply_work_reach(
    qpos: list[float],
    joint_by_name: dict[str, dict[str, Any]],
    phase: float,
) -> None:
    """Apply balanced dual-arm workbench reaching and manipulation motion."""
    theta = 2.0 * math.pi * phase
    s1 = math.sin(theta)
    c1 = math.cos(theta)

    # Stable athletic stance with slight forward inclination (+X rot -> -Y).
    qpos[2] -= 0.008 + 0.004 * (0.5 - 0.5 * c1)
    qw, qx, qy, qz = _quat_from_euler_xyz(
        roll_x=0.035 + 0.010 * s1,
        pitch_y=0.010 * c1,
        yaw_z=0.025 * s1,
    )
    qpos[3], qpos[4], qpos[5], qpos[6] = qw, qx, qy, qz

    _set_joint(qpos, joint_by_name, "flex_extension", -0.065 - 0.020 * s1)
    _set_joint(qpos, joint_by_name, "lat_bending", 0.018 * c1)
    _set_joint(qpos, joint_by_name, "axial_rotation", 0.045 * s1)

    for side in ("r", "l"):
        _set_joint(qpos, joint_by_name, f"hip_flexion_{side}", 0.08 + 0.015 * s1)
        _set_joint(qpos, joint_by_name, f"knee_angle_{side}", 0.09 + 0.015 * s1)
        _set_joint(qpos, joint_by_name, f"ankle_angle_{side}", 0.05 + 0.010 * s1)

    # Right arm reaches forward/inward while left stabilizes and alternates smoothly.
    _set_joint(qpos, joint_by_name, "elv_angle_r", 1.38 + 0.14 * c1)
    _set_joint(qpos, joint_by_name, "shoulder_elv_r", 0.68 + 0.18 * s1)
    _set_joint(qpos, joint_by_name, "shoulder_rot_r", 0.22 + 0.12 * c1)
    _set_joint(qpos, joint_by_name, "elbow_flexion_r", 0.92 - 0.22 * s1)
    _set_joint(qpos, joint_by_name, "pro_sup_r", 0.35 + 0.25 * c1)

    _set_joint(qpos, joint_by_name, "elv_angle_l", 1.36 - 0.12 * c1)
    _set_joint(qpos, joint_by_name, "shoulder_elv_l", 0.62 - 0.14 * s1)
    _set_joint(qpos, joint_by_name, "shoulder_rot_l", 0.20 - 0.10 * c1)
    _set_joint(qpos, joint_by_name, "elbow_flexion_l", 0.98 + 0.18 * s1)
    _set_joint(qpos, joint_by_name, "pro_sup_l", 0.30 - 0.20 * c1)


def sample_reference_qpos(
    rig_manifest: dict[str, Any],
    clip_name: str,
    phase: float,
    hand_posture: str | None = "open",
) -> list[float]:
    """Sample a deterministic, coupling-consistent Anthro-01 ``qpos`` target.

    Args:
        rig_manifest: Parsed ``robots/anthro-01/model/rig-manifest.json``.
        clip_name: One of ``"stand_neutral"``, ``"idle_breathing"``,
            ``"walk"``, or ``"work_reach"``.
        phase: Normalized cycle phase (wrapped modulo 1.0 into ``[0.0, 1.0)``).
        hand_posture: Optional hand posture name from ``rig_manifest["hand_postures"]``
            (``"open"``, ``"power_grasp"``, ``"pinch"``, ``"point"``) or ``None``.

    Returns:
        List of 129 finite floats representing MuJoCo ``qpos``.
    """
    if clip_name not in CLIP_NAMES:
        valid = ", ".join(CLIP_NAMES)
        raise ValueError(f"Unknown clip_name {clip_name!r}; expected one of: {valid}")
    if not math.isfinite(phase):
        raise ValueError(f"phase must be finite, got {phase!r}")

    wrapped_phase = float(phase) % 1.0
    qpos = build_standing_qpos(rig_manifest)
    joint_by_name = _joint_index_by_name(rig_manifest)

    if clip_name == "stand_neutral":
        pass
    elif clip_name == "idle_breathing":
        _apply_idle_breathing(qpos, joint_by_name, wrapped_phase)
    elif clip_name == "walk":
        _apply_walk_cycle(qpos, joint_by_name, wrapped_phase)
    elif clip_name == "work_reach":
        _apply_work_reach(qpos, joint_by_name, wrapped_phase)

    if hand_posture is not None:
        qpos = apply_hand_posture(rig_manifest, qpos, hand_posture)

    return apply_equality_couplings(rig_manifest, qpos, clamp_limits=True)


def build_reference_clips_payload(
    rig_manifest: dict[str, Any],
    samples_per_clip: int = 32,
) -> dict[str, Any]:
    """Build a JSON-serializable bundle of all normative clips and hand postures."""
    if samples_per_clip < 2:
        raise ValueError("samples_per_clip must be >= 2")

    clips_out: dict[str, Any] = {}
    for clip_name in CLIP_NAMES:
        meta = CLIP_METADATA[clip_name]
        hand_posture = str(meta["default_hand_posture"])
        n_frames = 1 if clip_name == "stand_neutral" else samples_per_clip
        phases = [idx / float(n_frames) for idx in range(n_frames)]
        frames = [
            [
                round(val, 7)
                for val in sample_reference_qpos(
                    rig_manifest,
                    clip_name,
                    ph,
                    hand_posture=hand_posture,
                )
            ]
            for ph in phases
        ]
        clips_out[clip_name] = {
            "cycle_seconds": float(meta["cycle_seconds"]),
            "loop": bool(meta["loop"]),
            "default_hand_posture": hand_posture,
            "description": str(meta["description"]),
            "phases": [round(ph, 7) for ph in phases],
            "qpos_frames": frames,
        }

    hand_postures_out: dict[str, dict[str, float]] = {}
    for hp_name in HAND_POSTURE_NAMES:
        if hp_name in rig_manifest["hand_postures"]:
            hand_postures_out[hp_name] = {
                k: round(float(v), 7)
                for k, v in sorted(rig_manifest["hand_postures"][hp_name].items())
            }

    return {
        "schema": "humanoid-robotics/anthro-reference-clips/1",
        "robot_id": "anthro-01",
        "nq": int(rig_manifest["model_summary"]["nq"]),
        "joint_names": [j["name"] for j in rig_manifest["joints"]],
        "clips": clips_out,
        "hand_postures": hand_postures_out,
    }


def export_reference_clips(
    rig_manifest: dict[str, Any],
    output_path: Path | str,
    samples_per_clip: int = 32,
) -> dict[str, Any]:
    """Write normative reference clips JSON to ``output_path`` and return payload."""
    payload = build_reference_clips_payload(
        rig_manifest, samples_per_clip=samples_per_clip
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="ascii",
    )
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export deterministic normative reference motion clips for Anthro-01."
    )
    parser.add_argument(
        "--rig-manifest",
        type=Path,
        default=DEFAULT_RIG_MANIFEST_PATH,
        help="Path to robots/anthro-01/model/rig-manifest.json",
    )
    parser.add_argument(
        "--export-json",
        type=Path,
        required=True,
        help="Output JSON file path for sampled normative clips and hand postures.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=32,
        help="Number of phase frames per periodic clip (default: 32).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    rig_manifest = load_rig_manifest(args.rig_manifest)
    payload = export_reference_clips(
        rig_manifest,
        args.export_json,
        samples_per_clip=args.samples,
    )
    clip_summary = ", ".join(
        f"{name}({len(clip['qpos_frames'])})"
        for name, clip in payload["clips"].items()
    )
    print(f"Exported Anthro-01 reference clips to {args.export_json}: {clip_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
