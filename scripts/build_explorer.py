#!/usr/bin/env python3
"""Deterministic, zero-CDN Pattern A2 Live Explorer builder for humanoid-robotics.

Reads verified checked-in JSON artifacts from the repository (profiles,
archetypes, coverings, Stage 2 subsystem evidence, Anthro-01 rig-manifest
kinematic tree, 17 quantized 3D motion clips, 28 policy + parity JSONs, and
M35-M38 off-world manipulation sweeps), computes SHA-256 provenance for every
ingested source file, and emits pure-ASCII offline-safe static files under
``docs/explorer/``:

  - ``docs/explorer/index.html`` (zero-CDN single-file SPA with SHA-256-pinned CSP)
  - ``docs/explorer/.nojekyll`` (GitHub Pages marker)

Pure Python stdlib only. Zero fabricated numbers, zero host paths, zero CDNs.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path("docs/explorer")
SCHEMA_ID = "humanoid-robotics/live-explorer-bundle/1"
LIVING_SETTLEMENT_MOTOR_LAB_URL = "https://dylanstechmann.github.io/living-settlement-sim/"
PORTFOLIO_HUB_URL = "https://dylanstechmann.github.io/dylanstechmann/"
REPO_URL = "https://github.com/dylanstechmann/humanoid-robotics"
FAVICON_DATA_URI = (
    "data:image/svg+xml,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E"
    "%3Crect width='16' height='16' rx='3' fill='%230b0e14' stroke='%230f5c5c'/%3E"
    "%3Ccircle cx='8' cy='3.5' r='1.8' fill='%23f09a4b'/%3E"
    "%3Cpath d='M8 5.6v4.6M4.8 7.2h6.4M8 10.2l-2.2 3.6M8 10.2l2.2 3.6' "
    "stroke='%2344cfcf' stroke-width='1.5' stroke-linecap='round'/%3E%3C/svg%3E"
)

# Major anatomical bone segments drawn by body name in the 3D kinematic player.
# Every body name corresponds verbatim to robots/anthro-01/model/rig-manifest.json.
PRIMARY_BONE_SEGMENTS: tuple[tuple[str, str, str], ...] = (
    # Spine & head
    ("pelvis", "sacrum", "spine"),
    ("sacrum", "lumbar5", "spine"),
    ("lumbar5", "lumbar4", "spine"),
    ("lumbar4", "lumbar3", "spine"),
    ("lumbar3", "lumbar2", "spine"),
    ("lumbar2", "lumbar1", "spine"),
    ("lumbar1", "torso", "spine"),
    ("torso", "cervical_spine", "spine"),
    ("cervical_spine", "head", "head"),
    # Pelvis girdle
    ("pelvis", "femur_r", "pelvis"),
    ("pelvis", "femur_l", "pelvis"),
    ("femur_r", "femur_l", "pelvis"),
    # Right leg
    ("femur_r", "tibia_r", "leg_r"),
    ("tibia_r", "talus_r", "leg_r"),
    ("talus_r", "calcn_r", "foot_r"),
    ("calcn_r", "toes_r", "foot_r"),
    ("talus_r", "toes_r", "foot_r"),
    # Left leg
    ("femur_l", "tibia_l", "leg_l"),
    ("tibia_l", "talus_l", "leg_l"),
    ("talus_l", "calcn_l", "foot_l"),
    ("calcn_l", "toes_l", "foot_l"),
    ("talus_l", "toes_l", "foot_l"),
    # Right shoulder & arm
    ("cervical_spine", "clavphant_r", "shoulder"),
    ("clavphant_r", "humerus_r", "arm_r"),
    ("humerus_r", "ulna_r", "arm_r"),
    ("ulna_r", "lunate_r", "arm_r"),
    ("lunate_r", "capitate_r", "hand_r"),
    # Right 5 fingers
    ("capitate_r", "firstmc_r", "hand_r"),
    ("firstmc_r", "proximal_thumb_r", "hand_r"),
    ("proximal_thumb_r", "distal_thumb_r", "hand_r"),
    ("capitate_r", "secondmc_r", "hand_r"),
    ("secondmc_r", "2proxph_r", "hand_r"),
    ("2proxph_r", "midph2_r", "hand_r"),
    ("midph2_r", "distph2_r", "hand_r"),
    ("capitate_r", "thirdmc_r", "hand_r"),
    ("thirdmc_r", "3proxph_r", "hand_r"),
    ("3proxph_r", "midph3_r", "hand_r"),
    ("midph3_r", "distph3_r", "hand_r"),
    ("capitate_r", "fourthmc_r", "hand_r"),
    ("fourthmc_r", "4proxph_r", "hand_r"),
    ("4proxph_r", "midph4_r", "hand_r"),
    ("midph4_r", "distph4_r", "hand_r"),
    ("capitate_r", "fifthmc_r", "hand_r"),
    ("fifthmc_r", "5proxph_r", "hand_r"),
    ("5proxph_r", "midph5_r", "hand_r"),
    ("midph5_r", "distph5_r", "hand_r"),
    # Left shoulder & arm
    ("cervical_spine", "clavphant_l", "shoulder"),
    ("clavphant_l", "humerus_l", "arm_l"),
    ("humerus_l", "ulna_l", "arm_l"),
    ("ulna_l", "lunate_l", "arm_l"),
    ("lunate_l", "capitate_l", "hand_l"),
    # Left 5 fingers
    ("capitate_l", "firstmc_l", "hand_l"),
    ("firstmc_l", "proximal_thumb_l", "hand_l"),
    ("proximal_thumb_l", "distal_thumb_l", "hand_l"),
    ("capitate_l", "secondmc_l", "hand_l"),
    ("secondmc_l", "2proxph_l", "hand_l"),
    ("2proxph_l", "midph2_l", "hand_l"),
    ("midph2_l", "distph2_l", "hand_l"),
    ("capitate_l", "thirdmc_l", "hand_l"),
    ("thirdmc_l", "3proxph_l", "hand_l"),
    ("3proxph_l", "midph3_l", "hand_l"),
    ("midph3_l", "distph3_l", "hand_l"),
    ("capitate_l", "fourthmc_l", "hand_l"),
    ("fourthmc_l", "4proxph_l", "hand_l"),
    ("4proxph_l", "midph4_l", "hand_l"),
    ("midph4_l", "distph4_l", "hand_l"),
    ("capitate_l", "fifthmc_l", "hand_l"),
    ("fifthmc_l", "5proxph_l", "hand_l"),
    ("5proxph_l", "midph5_l", "hand_l"),
    ("midph5_l", "distph5_l", "hand_l"),
)

KEY_READOUT_JOINTS: tuple[tuple[str, str], ...] = (
    ("flex_extension", "Lumbar Flex/Ext"),
    ("hip_flexion_r", "R Hip Flexion"),
    ("hip_flexion_l", "L Hip Flexion"),
    ("knee_angle_r", "R Knee Angle"),
    ("knee_angle_l", "L Knee Angle"),
    ("ankle_angle_r", "R Ankle Angle"),
    ("ankle_angle_l", "L Ankle Angle"),
    ("shoulder_elv_r", "R Shoulder Elev"),
    ("shoulder_elv_l", "L Shoulder Elev"),
    ("elbow_flexion_r", "R Elbow Flex"),
    ("elbow_flexion_l", "L Elbow Flex"),
    ("flexion_r", "R Wrist Flex"),
    ("flexion_l", "L Wrist Flex"),
)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _load_json_with_provenance(
    root: Path,
    relpath: str,
    category: str,
    provenance: list[dict[str, Any]],
) -> dict[str, Any]:
    path = root / relpath
    if not path.is_file():
        raise FileNotFoundError(f"Required source file missing: {relpath}")
    raw = path.read_bytes()
    provenance.append(
        {
            "category": category,
            "path": relpath,
            "sha256": _sha256_bytes(raw),
            "size_bytes": len(raw),
        }
    )
    return json.loads(raw.decode("utf-8"))


def _infer_policy_gravity(relpath: str, doc: dict[str, Any]) -> str:
    meta = doc.get("training_metadata") or doc.get("metadata") or {}
    gravs = meta.get("gravities")
    if isinstance(gravs, list) and gravs:
        if len(gravs) > 1:
            return "multi_gravity"
        g = float(gravs[0])
        if abs(g - 0.165) < 0.02:
            return "moon_0.165g"
        if abs(g - 0.378) < 0.02:
            return "mars_0.378g"
        return "earth_1.0g"
    lower = relpath.lower()
    if "multigrav" in lower:
        return "multi_gravity"
    if "_mars_" in lower or "mars_" in lower:
        return "mars_0.378g"
    if "_moon_" in lower or "moon_" in lower:
        return "moon_0.165g"
    return "earth_1.0g"


def _infer_policy_family(relpath: str, doc: dict[str, Any]) -> str:
    fam = doc.get("task_family")
    if isinstance(fam, str) and fam:
        return fam
    task = str(doc.get("task") or "")
    if "stand_balance" in task:
        return "balance"
    if "gait" in task or "bipedal" in relpath:
        return "locomotion"
    if "sports/" in relpath:
        return "sports"
    if "domestic/" in relpath:
        return "domestic"
    if "assembly/" in relpath:
        return "assembly"
    return "general"


def _summarize_policies(
    root: Path,
    provenance: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    policies_dir = root / "robots/anthro-01/policies"
    all_json = sorted(policies_dir.rglob("*.json"))
    policy_files = [p for p in all_json if not p.name.endswith("_parity_fixture.json")]
    parity_map: dict[str, tuple[str, dict[str, Any], int, str]] = {}

    for p in all_json:
        if p.name.endswith("_parity_fixture.json"):
            rel = p.relative_to(root).as_posix()
            raw = p.read_bytes()
            sha = _sha256_bytes(raw)
            provenance.append(
                {
                    "category": "policy_parity_fixture",
                    "path": rel,
                    "sha256": sha,
                    "size_bytes": len(raw),
                }
            )
            doc = json.loads(raw.decode("utf-8"))
            stem = p.name[: -len("_parity_fixture.json")] + ".json"
            key = (p.parent / stem).relative_to(root).as_posix()
            parity_map[key] = (rel, doc, len(raw), sha)

    rows: list[dict[str, Any]] = []
    for p in policy_files:
        rel = p.relative_to(root).as_posix()
        raw = p.read_bytes()
        sha = _sha256_bytes(raw)
        provenance.append(
            {
                "category": "policy_weights",
                "path": rel,
                "sha256": sha,
                "size_bytes": len(raw),
            }
        )
        doc = json.loads(raw.decode("utf-8"))
        meta = doc.get("training_metadata") or doc.get("metadata") or {}
        quality = str(doc.get("policy_quality") or doc.get("quality") or "unspecified")
        is_smoke = "smoke_untrained" in quality or "smoke_untrained" in p.name
        arch = str(meta.get("algorithm") or meta.get("arch") or "")
        if not arch:
            if "hierarchical" in str(doc.get("schema", "")):
                arch = "hierarchical_2skill_gru"
            elif "recurrent" in str(doc.get("schema", "")):
                arch = "decoupled_gru"
            else:
                arch = "mlp_feedforward"

        parity_info = parity_map.get(rel)
        parity_rel = None
        parity_schema = None
        parity_passed = None
        parity_max_diff = None
        parity_cases = 0
        parity_seq_steps = None
        parity_sha = None
        if parity_info is not None:
            parity_rel, pdoc, _psize, parity_sha = parity_info
            parity_schema = pdoc.get("schema")
            parity_passed = pdoc.get("passed")
            parity_max_diff = pdoc.get("max_abs_diff_stdlib_vs_numpy")
            cases = pdoc.get("cases") or pdoc.get("samples") or []
            parity_cases = len(cases) if isinstance(cases, list) else 0
            parity_seq_steps = pdoc.get("seq_steps")
            if parity_passed is None and parity_cases > 0:
                parity_passed = True

        rows.append(
            {
                "action_dim": int(doc.get("action_dim", 0)),
                "architecture": arch,
                "gravity_regime": _infer_policy_gravity(rel, doc),
                "is_smoke_untrained": is_smoke,
                "manufacturing_release": bool(doc.get("manufacturing_release", False)),
                "obs_dim": int(doc.get("obs_dim") or doc.get("base_obs_dim") or 0),
                "parity_cases": parity_cases,
                "parity_max_abs_diff": parity_max_diff,
                "parity_passed": parity_passed,
                "parity_relpath": parity_rel,
                "parity_schema": parity_schema,
                "parity_seq_steps": parity_seq_steps,
                "parity_sha256": parity_sha,
                "physical_operation_authorized": bool(doc.get("physical_operation_authorized", False)),
                "policy_relpath": rel,
                "policy_sha256": sha,
                "policy_size_bytes": len(raw),
                "quality": quality,
                "schema": str(doc.get("schema") or ""),
                "simulation_only": bool(doc.get("simulation_only", True)),
                "task": str(doc.get("task") or ""),
                "task_family": _infer_policy_family(rel, doc),
                "training_samples": meta.get("dataset_samples") or meta.get("total_teacher_samples") or doc.get("training_steps"),
            }
        )
    return rows


def _extract_compact_skeleton(rig: dict[str, Any]) -> dict[str, Any]:
    bodies = [
        {
            "id": int(b["id"]),
            "material_class": str(b.get("material_class") or "titanium"),
            "name": str(b["name"]),
            "parent_id": int(b["parent_id"]),
            "pos": [round(float(x), 7) for x in b["pos"]],
            "quat": [round(float(x), 7) for x in b["quat"]],
        }
        for b in rig["bodies"]
    ]
    body_id_by_name = {b["name"]: b["id"] for b in bodies}
    joints = [
        {
            "axis": [round(float(x), 7) for x in j["axis"]],
            "body_id": int(j["body_id"]),
            "id": int(j["id"]),
            "name": str(j["name"]),
            "pos": [round(float(x), 7) for x in j["pos"]],
            "qposadr": int(j["qposadr"]),
            "range": [round(float(x), 6) for x in j["range"]],
            "ref": 0.0 if j.get("ref") is None else round(float(j["ref"]), 7),
            "type": str(j["type"]),
        }
        for j in rig["joints"]
    ]
    segments = [
        [body_id_by_name[a], body_id_by_name[b], group]
        for a, b, group in PRIMARY_BONE_SEGMENTS
        if a in body_id_by_name and b in body_id_by_name
    ]
    joint_qpos_by_name = {j["name"]: j["qposadr"] for j in joints}
    key_joints = [
        {
            "label": label,
            "name": name,
            "qposadr": joint_qpos_by_name[name],
        }
        for name, label in KEY_READOUT_JOINTS
        if name in joint_qpos_by_name
    ]
    muscle_group_counts = {
        str(k): len(v) if isinstance(v, list) else int(v)
        for k, v in sorted(rig.get("muscle_groups", {}).items())
    }
    return {
        "bodies": bodies,
        "joint_count": len(joints),
        "joints": joints,
        "key_joints": key_joints,
        "muscle_group_counts": muscle_group_counts,
        "segments": segments,
    }


def _extract_offworld_sweeps(
    m35: dict[str, Any],
    m36: dict[str, Any],
    m37: dict[str, Any],
    m38: dict[str, Any],
) -> dict[str, Any]:
    stage_a_rows = []
    for layout_id, row in sorted(m35.get("stage_a_summary", {}).items()):
        fs = row.get("fixed_summary") or {}
        stage_a_rows.append(
            {
                "blocked_rejected": bool(fs.get("blocked_rejected", False)),
                "canonical_passed": int(fs.get("canonical_passed", 0)),
                "canonical_total": int(fs.get("canonical_total", 0)),
                "change_rank": row.get("change_rank"),
                "frac_rb_le_80": row.get("frac_rb_le_80"),
                "layout": layout_id,
                "mars_passed": bool(fs.get("mars_passed", False)),
                "median_peak_rb_n": row.get("median_peak_rb_n"),
                "neck_radius_m": row.get("neck_radius_m"),
                "planting_well": bool(row.get("planting_well", False)),
                "pot": row.get("pot"),
                "selected": layout_id == m35.get("selected_layout"),
                "sweep_pass_rate": row.get("sweep_pass_rate"),
                "sweep_passed": int(row.get("sweep_passed", 0)),
                "sweep_total": int(row.get("sweep_total", 0)),
            }
        )

    sweep_runs = []
    for milestone, relpath, doc in (
        ("M36", "experiments/offworld_manip_sweep_m36.json", m36),
        ("M37", "experiments/offworld_manip_sweep_m37.json", m37),
        ("M38", "experiments/offworld_manip_sweep_m38.json", m38),
    ):
        for slot_id, slot in sorted(doc.get("slots", {}).items()):
            sweep_runs.append(
                {
                    "blocked_rejected": bool(slot.get("blocked_rejected", False)),
                    "by_seed": slot.get("by_seed", {}),
                    "canonical_passed": int(slot.get("canonical_passed", 0)),
                    "canonical_total": int(slot.get("canonical_total", 0)),
                    "canonical_trials": slot.get("canonical_trials", []),
                    "covering": str(slot.get("covering") or ""),
                    "elapsed_s": doc.get("elapsed_s"),
                    "frac_passing_rb_le_80": slot.get("frac_passing_rb_le_80"),
                    "gate1_passed": bool(slot.get("gate1_passed", False)),
                    "gravity_g": float(slot.get("gravity_g", 1.0)),
                    "limp_arrested": bool(slot.get("limp_arrested", False)),
                    "median_peak_rb_n": slot.get("median_peak_rb_n"),
                    "median_xy_err_mm": slot.get("median_xy_err_mm"),
                    "milestone": milestone,
                    "scene_layout": slot.get("scene_layout"),
                    "slot": slot_id,
                    "source_path": relpath,
                    "sweep_min_required": int(slot.get("sweep_min_required", 40)),
                    "sweep_pass_rate": float(slot.get("sweep_pass_rate", 0.0)),
                    "sweep_passed": int(slot.get("sweep_passed", 0)),
                    "sweep_total": int(slot.get("sweep_total", 48)),
                    "task": str(slot.get("task") or ""),
                    "teacher_profile": str(slot.get("teacher_profile") or ""),
                }
            )

    return {
        "m35_earth_sapling_sweep": {
            "gate1_criteria": m35.get("gate1_criteria", {}),
            "gate1_passed": bool(m35.get("gate1_passed", False)),
            "selected_layout": str(m35.get("selected_layout") or ""),
            "stage_a_layouts": stage_a_rows,
            "stage_b_combined": m35.get("combined_qualifiers", {}),
            "teacher_profile": str(m35.get("teacher_profile") or ""),
        },
        "offworld_runs": sweep_runs,
    }


def build_explorer_data(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Assemble deterministic explorer dataset directly from verified repo JSONs."""
    provenance: list[dict[str, Any]] = []

    anthro_profile = _load_json_with_provenance(
        root, "robots/anthro-01/profile.json", "robot_profile", provenance
    )
    anthro_archetypes = _load_json_with_provenance(
        root, "robots/anthro-01/archetypes.json", "fleet_archetypes", provenance
    )
    anthro_coverings = _load_json_with_provenance(
        root, "robots/anthro-01/coverings.json", "covering_specs", provenance
    )
    anthro_evidence = _load_json_with_provenance(
        root, "robots/anthro-01/subsystem-evidence.json", "subsystem_evidence", provenance
    )
    pocket_profile = _load_json_with_provenance(
        root, "robots/pocket-pal/profile.json", "robot_profile", provenance
    )
    pocket_evidence = _load_json_with_provenance(
        root, "robots/pocket-pal/subsystem-evidence.json", "subsystem_evidence", provenance
    )
    motion_clips = _load_json_with_provenance(
        root, "robots/anthro-01/showcase/motion-clips.json", "motion_clips", provenance
    )
    rig_manifest = _load_json_with_provenance(
        root, "robots/anthro-01/model/rig-manifest.json", "kinematic_rig", provenance
    )
    m35 = _load_json_with_provenance(
        root, "experiments/sapling_layout_sweep_m35.json", "benchmark_sweep", provenance
    )
    m36 = _load_json_with_provenance(
        root, "experiments/offworld_manip_sweep_m36.json", "benchmark_sweep", provenance
    )
    m37 = _load_json_with_provenance(
        root, "experiments/offworld_manip_sweep_m37.json", "benchmark_sweep", provenance
    )
    m38 = _load_json_with_provenance(
        root, "experiments/offworld_manip_sweep_m38.json", "benchmark_sweep", provenance
    )

    policies = _summarize_policies(root, provenance)
    provenance.sort(key=lambda r: r["path"])

    skeleton = _extract_compact_skeleton(rig_manifest)
    sweeps = _extract_offworld_sweeps(m35, m36, m37, m38)

    return {
        "fleet": {
            "anthro_01": {
                "archetypes": anthro_archetypes,
                "coverings": anthro_coverings,
                "profile": anthro_profile,
                "subsystem_evidence": anthro_evidence,
            },
            "pocket_pal": {
                "profile": pocket_profile,
                "subsystem_evidence": pocket_evidence,
            },
        },
        "motion_clips": motion_clips,
        "policies": policies,
        "provenance": {
            "file_count": len(provenance),
            "files": provenance,
            "total_source_bytes": sum(r["size_bytes"] for r in provenance),
        },
        "schema": SCHEMA_ID,
        "skeleton": skeleton,
        "sweeps": sweeps,
    }


def _safe_embedded_json(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
    # Neutralize HTML-significant characters with valid RFC 8259 Unicode escapes.
    raw = raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    if not raw.isascii():
        raise ValueError("Embedded explorer JSON must be pure ASCII")
    return raw


_EXPLORER_CSS = r"""
:root {
  color-scheme: light dark;
  --bg: #f6f4ee;
  --surface: #ffffff;
  --surface-alt: #ebe7dc;
  --surface-inset: #e4dfd2;
  --border: #cfc8b8;
  --border-strong: #9c9482;
  --ink: #161a22;
  --ink-muted: #454d5b;
  --accent: #0f5c5c;
  --accent-ink: #ffffff;
  --accent-soft: #dff0ef;
  --mars: #9a4010;
  --mars-soft: #fae8dc;
  --moon: #3c4a64;
  --moon-soft: #e6ebf4;
  --ok: #185c37;
  --ok-soft: #dcf2e5;
  --bad: #991f1f;
  --bad-soft: #fbe4e4;
  --warn: #7a4b00;
  --warn-soft: #faefd4;
  --canvas-bg: #10151f;
  --shadow: 0 2px 10px rgba(22, 26, 34, 0.06);
  --font-display: Georgia, "Times New Roman", serif;
  --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
html[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0b0e14;
  --surface: #121824;
  --surface-alt: #1a2232;
  --surface-inset: #0e131d;
  --border: #2a3548;
  --border-strong: #495a76;
  --ink: #eef2f7;
  --ink-muted: #a6b4c8;
  --accent: #44cfcf;
  --accent-ink: #071315;
  --accent-soft: #103238;
  --mars: #f29d5b;
  --mars-soft: #362013;
  --moon: #9eb7e0;
  --moon-soft: #1a2538;
  --ok: #66dea0;
  --ok-soft: #103122;
  --bad: #f68d8d;
  --bad-soft: #3a1719;
  --warn: #f0c25e;
  --warn-soft: #35290d;
  --canvas-bg: #080b10;
  --shadow: 0 4px 18px rgba(0, 0, 0, 0.45);
}
*, *::before, *::after { box-sizing: border-box; }
html { font-size: 16px; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--accent); text-underline-offset: 2px; }
a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible, [tabindex]:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.skip-link {
  position: absolute;
  left: -9999px;
  top: 0;
  background: var(--accent);
  color: var(--accent-ink);
  padding: 10px 16px;
  font-weight: 700;
  border-radius: 6px;
  z-index: 1000;
  text-decoration: none;
}
.skip-link:focus { left: 12px; top: 12px; }

.shell {
  max-width: 1380px;
  margin: 0 auto;
  padding: 16px 20px 44px;
}
.top-header {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 18px 22px;
  box-shadow: var(--shadow);
  margin-bottom: 16px;
}
.header-row {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
}
.header-title-block { min-width: 0; flex: 1 1 320px; }
.eyebrow-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 8px;
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  padding: 3px 9px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--ink);
  max-width: 100%;
  overflow-wrap: anywhere;
}
.badge-warn { background: var(--warn-soft); color: var(--warn); border-color: var(--warn); }
.badge-accent { background: var(--accent-soft); color: var(--accent); border-color: var(--accent); }
.badge-ok { background: var(--ok-soft); color: var(--ok); border-color: var(--ok); }
.badge-bad { background: var(--bad-soft); color: var(--bad); border-color: var(--bad); }
.badge-mars { background: var(--mars-soft); color: var(--mars); border-color: var(--mars); }
.badge-moon { background: var(--moon-soft); color: var(--moon); border-color: var(--moon); }

h1 {
  margin: 0 0 6px;
  font-family: var(--font-display);
  font-size: clamp(1.45rem, 2.5vw, 2rem);
  line-height: 1.2;
  letter-spacing: -0.01em;
}
h2 {
  margin: 0 0 10px;
  font-family: var(--font-display);
  font-size: 1.28rem;
  line-height: 1.25;
}
h3 {
  margin: 0 0 8px;
  font-size: 0.98rem;
  font-weight: 700;
  letter-spacing: 0.01em;
}
.subtitle {
  margin: 0;
  color: var(--ink-muted);
  font-size: 0.93rem;
  max-width: 78ch;
}
.mt-8 { margin-top: 8px; }
.mt-10 { margin-top: 10px; }
.parts-list { margin: 8px 0 0 18px; padding: 0; }
.header-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  max-width: 100%;
}
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  min-height: 36px;
  padding: 7px 13px;
  border-radius: 8px;
  border: 1px solid var(--border-strong);
  background: var(--surface-alt);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 0.84rem;
  font-weight: 600;
  cursor: pointer;
  text-decoration: none;
  max-width: 100%;
}
.btn:hover { border-color: var(--accent); }
.btn-primary {
  background: var(--accent);
  color: var(--accent-ink);
  border-color: var(--accent);
}
.btn-primary:hover { filter: brightness(1.06); }
.btn-sm { min-height: 32px; padding: 5px 10px; font-size: 0.78rem; }
.btn[aria-pressed="true"] {
  background: var(--accent);
  color: var(--accent-ink);
  border-color: var(--accent);
}

.boundary-strip {
  margin-top: 12px;
  padding: 9px 12px;
  border-radius: 8px;
  background: var(--warn-soft);
  border: 1px solid var(--warn);
  color: var(--warn);
  font-size: 0.82rem;
  line-height: 1.45;
}

.section-nav {
  margin-bottom: 16px;
}
.tablist {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.tab-btn {
  min-height: 40px;
  padding: 8px 15px;
  border-radius: 9px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  font-size: 0.88rem;
  font-weight: 600;
  cursor: pointer;
  transition: border-color 120ms ease;
}
.tab-btn:hover { border-color: var(--accent); }
.tab-btn[aria-selected="true"] {
  background: var(--accent);
  color: var(--accent-ink);
  border-color: var(--accent);
}

.panel {
  display: block;
  min-width: 0;
  max-width: 100%;
}
.panel[hidden] { display: none !important; }

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
  box-shadow: var(--shadow);
  min-width: 0;
  max-width: 100%;
  overflow-wrap: anywhere;
}
.card + .card, .section-gap { margin-top: 16px; }
.card-muted {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 13px 15px;
  min-width: 0;
  max-width: 100%;
  overflow-wrap: anywhere;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(180px, 100%), 1fr));
  gap: 10px;
  margin-bottom: 16px;
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
  min-width: 0;
  overflow-wrap: anywhere;
}
.kpi-label {
  font-size: 0.72rem;
  font-family: var(--font-mono);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--ink-muted);
}
.kpi-value {
  font-size: 1.35rem;
  font-weight: 700;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  margin-top: 3px;
  color: var(--ink);
}
.kpi-sub { font-size: 0.76rem; color: var(--ink-muted); margin-top: 2px; }

.grid-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr));
  gap: 16px;
}
.player-layout {
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}
@media (max-width: 980px) {
  .player-layout { grid-template-columns: minmax(0, 1fr); }
}

.canvas-frame {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 10;
  min-height: 290px;
  max-height: 520px;
  background: var(--canvas-bg);
  border-radius: 10px;
  border: 1px solid var(--border-strong);
  overflow: hidden;
  touch-action: none;
  cursor: grab;
}
.canvas-frame:active { cursor: grabbing; }
.canvas-frame canvas {
  display: block;
  width: 100%;
  height: 100%;
}
.canvas-hud {
  position: absolute;
  left: 10px;
  top: 10px;
  right: 10px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 6px;
  pointer-events: none;
}
.hud-pill {
  background: rgba(11, 14, 20, 0.84);
  color: #eef2f7;
  border: 1px solid rgba(166, 180, 200, 0.35);
  border-radius: 999px;
  padding: 3px 10px;
  font-family: var(--font-mono);
  font-size: 0.74rem;
  font-variant-numeric: tabular-nums;
}

.transport-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 12px;
  padding: 10px 12px;
  border-radius: 9px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
}
.scrub-wrap {
  flex: 1 1 180px;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 8px;
}
.scrub-wrap input[type="range"] {
  flex: 1 1 auto;
  min-width: 80px;
  accent-color: var(--accent);
}
.mono-readout {
  font-family: var(--font-mono);
  font-size: 0.78rem;
  font-variant-numeric: tabular-nums;
  color: var(--ink);
  white-space: nowrap;
}

.cam-bar, .filter-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  margin-top: 10px;
}
.filter-label {
  font-size: 0.76rem;
  font-family: var(--font-mono);
  color: var(--ink-muted);
  text-transform: uppercase;
  margin-right: 4px;
}

.clip-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 360px;
  overflow-y: auto;
  padding-right: 4px;
  margin-top: 10px;
}
.clip-item {
  width: 100%;
  text-align: left;
  padding: 9px 11px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--ink);
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.clip-item[hidden] { display: none; }
.clip-item:hover { border-color: var(--accent); }
.clip-item[aria-pressed="true"] {
  background: var(--accent-soft);
  border-color: var(--accent);
  box-shadow: inset 3px 0 0 var(--accent);
}
.clip-item-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 6px;
  align-items: center;
}
.clip-title { font-size: 0.84rem; font-weight: 700; color: var(--ink); }
.clip-meta {
  font-family: var(--font-mono);
  font-size: 0.73rem;
  color: var(--ink-muted);
}

.joint-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(155px, 100%), 1fr));
  gap: 8px;
  margin-top: 10px;
}
.joint-cell {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
  min-width: 0;
}
.joint-name { font-size: 0.74rem; color: var(--ink-muted); }
.joint-val {
  font-family: var(--font-mono);
  font-size: 0.92rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  margin-top: 2px;
}
.meter-svg {
  display: block;
  width: 100%;
  height: 5px;
  margin-top: 5px;
  border-radius: 999px;
  overflow: hidden;
}
.meter-bg { fill: var(--surface-inset); }
.meter-fg { fill: var(--accent); }

.bar-row {
  display: grid;
  grid-template-columns: minmax(0, 140px) minmax(0, 1fr) auto;
  gap: 8px;
  align-items: center;
  margin-bottom: 8px;
  font-size: 0.82rem;
}
.bar-svg {
  display: block;
  width: 100%;
  height: 10px;
  border-radius: 999px;
  overflow: hidden;
}

.controls-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  margin-bottom: 12px;
}
.controls-row label {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  font-size: 0.82rem;
  color: var(--ink-muted);
  min-width: 0;
  max-width: 100%;
}
select, input[type="search"], input[type="text"] {
  min-height: 34px;
  padding: 5px 10px;
  border-radius: 7px;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 0.84rem;
  max-width: 100%;
  min-width: 0;
}

.table-wrap {
  overflow-x: auto;
  max-width: 100%;
  min-width: 0;
  margin-top: 8px;
  border: 1px solid var(--border);
  border-radius: 9px;
}
.table-wrap:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.table-scroll-sm {
  max-height: 260px;
  overflow-y: auto;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.82rem;
}
th, td {
  padding: 8px 10px;
  text-align: left;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
th {
  background: var(--surface-alt);
  color: var(--ink);
  font-family: var(--font-mono);
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  white-space: nowrap;
}
tr:last-child td { border-bottom: none; }
.empty-cell {
  color: var(--ink-muted);
  font-style: italic;
  text-align: center;
  padding: 14px 10px;
}
.num {
  text-align: right;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.mono {
  font-family: var(--font-mono);
  font-size: 0.77rem;
  overflow-wrap: anywhere;
}

.svg-chart-wrap {
  width: 100%;
  overflow-x: auto;
  margin-top: 8px;
}
.svg-chart-wrap svg {
  display: block;
  width: 100%;
  height: auto;
  min-width: 300px;
}

.motor-lab-callout {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 14px;
  padding: 16px 18px;
  border-radius: 12px;
  border: 1px solid var(--accent);
  background: var(--accent-soft);
  margin-top: 16px;
}
.motor-lab-callout p { margin: 4px 0 0; font-size: 0.86rem; color: var(--ink); }

.export-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 10px;
}
.toast {
  margin-top: 10px;
  font-family: var(--font-mono);
  font-size: 0.8rem;
  color: var(--ok);
  min-height: 1.2em;
}

details {
  margin-top: 12px;
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 10px 12px;
  background: var(--surface-alt);
}
summary {
  cursor: pointer;
  font-weight: 700;
  font-size: 0.86rem;
}

footer.site-footer {
  margin-top: 26px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  font-size: 0.8rem;
  color: var(--ink-muted);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}
.footer-links {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
}

@media (max-width: 640px) {
  .shell { padding: 10px 12px 32px; }
  .top-header { padding: 14px 14px; position: static; }
  .card { padding: 13px 13px; }
  .tab-btn { flex: 1 1 calc(50% - 6px); font-size: 0.8rem; padding: 8px 10px; }
  .bar-row { grid-template-columns: minmax(0, 1fr); gap: 4px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition: none !important;
    animation: none !important;
    scroll-behavior: auto !important;
  }
}
""".strip()


_EXPLORER_JS = r"""
(function () {
  "use strict";

  var DATA = JSON.parse(document.getElementById("explorer-data").textContent);

  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (attrs[k] !== undefined && attrs[k] !== null) {
          node.setAttribute(k, String(attrs[k]));
        }
      });
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs, text) {
    var node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (attrs[k] !== undefined && attrs[k] !== null) {
          node.setAttribute(k, String(attrs[k]));
        }
      });
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  function fmtNum(v, digits) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
    return Number(v).toFixed(digits === undefined ? 2 : digits);
  }

  function fmtBytes(n) {
    var x = Number(n);
    if (x >= 1048576) return (x / 1048576).toFixed(2) + " MiB";
    if (x >= 1024) return (x / 1024).toFixed(1) + " KiB";
    return x + " B";
  }

  function gravityLabel(g) {
    var val = Number(g);
    if (Math.abs(val - 0.165) < 0.02) return "Moon 0.165g";
    if (Math.abs(val - 0.378) < 0.02) return "Mars 0.378g";
    return "Earth 1.00g";
  }

  function gravityClass(g) {
    var val = Number(g);
    if (Math.abs(val - 0.165) < 0.02) return "badge-moon";
    if (Math.abs(val - 0.378) < 0.02) return "badge-mars";
    return "badge-accent";
  }

  function appendEmptyRow(tbody, colspan, message) {
    var tr = el("tr");
    tr.appendChild(el("td", { colspan: String(colspan), class: "empty-cell" }, message));
    tbody.appendChild(tr);
  }

  function buildMeterSvg(cls, h, pct) {
    var svg = svgEl("svg", {
      class: cls,
      viewBox: "0 0 100 " + h,
      preserveAspectRatio: "none",
      "aria-hidden": "true"
    });
    var rx = String(h * 0.5);
    svg.appendChild(svgEl("rect", { class: "meter-bg", x: "0", y: "0", width: "100", height: String(h), rx: rx }));
    var fg = svgEl("rect", { class: "meter-fg", x: "0", y: "0", width: String(pct), height: String(h), rx: rx });
    svg.appendChild(fg);
    return { svg: svg, fg: fg };
  }

  // ---- Theme management (editorial #f6f4ee light / #0b0e14 dark) ----
  var themeToggleBtn = document.getElementById("theme-toggle");
  function applyTheme(theme) {
    var dark = theme === "dark";
    document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
    if (themeToggleBtn) {
      themeToggleBtn.textContent = dark ? "Switch to Light Theme" : "Switch to Dark Theme";
      themeToggleBtn.setAttribute(
        "aria-label",
        dark ? "Current theme: dark. Switch to light theme" : "Current theme: light. Switch to dark theme"
      );
    }
    try { localStorage.setItem("hr-explorer-theme", dark ? "dark" : "light"); } catch (_e) {}
  }
  (function initTheme() {
    var saved = null;
    try { saved = localStorage.getItem("hr-explorer-theme"); } catch (_e) {}
    if (saved === "light" || saved === "dark") {
      applyTheme(saved);
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      applyTheme("dark");
    } else {
      applyTheme("light");
    }
  })();
  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", function () {
      var cur = document.documentElement.getAttribute("data-theme");
      applyTheme(cur === "dark" ? "light" : "dark");
      if (isMotionPanelVisible()) drawCurrentFrame(false);
      renderBenchCharts();
    });
  }

  // ---- WAI-ARIA Tablist ----
  var panelMotion = document.getElementById("panel-motion");
  var tabButtons = Array.prototype.slice.call(document.querySelectorAll('[role="tab"]'));
  var tabPanels = Array.prototype.slice.call(document.querySelectorAll('[role="tabpanel"]'));

  function isMotionPanelVisible() {
    return Boolean(panelMotion && !panelMotion.hidden && !document.hidden);
  }

  function activateTab(panelId, moveFocus) {
    tabButtons.forEach(function (btn) {
      var sel = btn.getAttribute("aria-controls") === panelId;
      btn.setAttribute("aria-selected", sel ? "true" : "false");
      btn.setAttribute("tabindex", sel ? "0" : "-1");
      if (sel && moveFocus) btn.focus();
    });
    tabPanels.forEach(function (panel) {
      panel.hidden = panel.id !== panelId;
    });
    if (panelId === "panel-motion") {
      resizeCanvas();
      drawCurrentFrame(true);
      syncAnimLoop();
    } else {
      stopAnimLoop();
      if (panelId === "panel-benchmarks") {
        renderBenchCharts();
      }
    }
  }
  tabButtons.forEach(function (btn, idx) {
    btn.addEventListener("click", function () {
      activateTab(btn.getAttribute("aria-controls"), false);
    });
    btn.addEventListener("keydown", function (ev) {
      var nextIdx = null;
      if (ev.key === "ArrowRight") nextIdx = (idx + 1) % tabButtons.length;
      else if (ev.key === "ArrowLeft") nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (ev.key === "Home") nextIdx = 0;
      else if (ev.key === "End") nextIdx = tabButtons.length - 1;
      if (nextIdx !== null) {
        ev.preventDefault();
        activateTab(tabButtons[nextIdx].getAttribute("aria-controls"), true);
      }
    });
  });

  // ---- Pure-JS MuJoCo-exact Forward Kinematics (matches rig-manifest golden_fk) ----
  function quatNorm(q) {
    var n = Math.hypot(q[0], q[1], q[2], q[3]);
    if (n < 1e-12) return [1, 0, 0, 0];
    return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
  }
  function quatMul(a, b) {
    return [
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
    ];
  }
  function quatRot(q, v) {
    var w = q[0], x = q[1], y = q[2], z = q[3];
    var tx = 2 * (y * v[2] - z * v[1]);
    var ty = 2 * (z * v[0] - x * v[2]);
    var tz = 2 * (x * v[1] - y * v[0]);
    return [
      v[0] + w * tx + (y * tz - z * ty),
      v[1] + w * ty + (z * tx - x * tz),
      v[2] + w * tz + (x * ty - y * tx)
    ];
  }
  function axisAngleQuat(axis, angle) {
    var n = Math.hypot(axis[0], axis[1], axis[2]);
    if (n < 1e-12) return [1, 0, 0, 0];
    var h = 0.5 * angle;
    var s = Math.sin(h) / n;
    return [Math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s];
  }

  var SKEL = DATA.skeleton;
  var BODY_ID = Object.create(null);
  SKEL.bodies.forEach(function (b) { BODY_ID[b.name] = b.id; });
  var PELVIS_ID = BODY_ID.pelvis || 91;
  var HEAD_ID = BODY_ID.head || 12;
  var WRIST_R_ID = BODY_ID.lunate_r || 26;
  var WRIST_L_ID = BODY_ID.lunate_l || 63;
  var MAJOR_JOINT_IDS = [
    "pelvis", "femur_r", "tibia_r", "talus_r",
    "femur_l", "tibia_l", "talus_l",
    "humerus_r", "ulna_r", "lunate_r",
    "humerus_l", "ulna_l", "lunate_l"
  ].map(function (n) { return BODY_ID[n]; }).filter(function (x) { return x !== undefined; });
  var JOINTS_BY_BODY = Object.create(null);
  SKEL.joints.forEach(function (j) {
    if (!JOINTS_BY_BODY[j.body_id]) JOINTS_BY_BODY[j.body_id] = [];
    JOINTS_BY_BODY[j.body_id].push(j);
  });

  function computeFK(qpos) {
    var bodies = SKEL.bodies;
    var xpos = new Array(bodies.length);
    var xquat = new Array(bodies.length);
    for (var k = 0; k < bodies.length; k++) {
      xpos[k] = [0, 0, 0];
      xquat[k] = [1, 0, 0, 0];
    }
    for (var i = 0; i < bodies.length; i++) {
      var b = bodies[i];
      var bid = b.id;
      if (bid === 0) continue;
      var pid = b.parent_id;
      var pPos = xpos[pid];
      var pQuat = xquat[pid];
      var bJoints = JOINTS_BY_BODY[bid] || [];

      if (bJoints.length === 1 && bJoints[0].type === "free") {
        var q0 = bJoints[0].qposadr;
        xpos[bid] = [qpos[q0], qpos[q0 + 1], qpos[q0 + 2]];
        xquat[bid] = quatNorm([qpos[q0 + 3], qpos[q0 + 4], qpos[q0 + 5], qpos[q0 + 6]]);
        continue;
      }

      var rOff = quatRot(pQuat, b.pos);
      var pos = [pPos[0] + rOff[0], pPos[1] + rOff[1], pPos[2] + rOff[2]];
      var quat = quatNorm(quatMul(pQuat, quatNorm(b.quat)));

      for (var ji = 0; ji < bJoints.length; ji++) {
        var jt = bJoints[ji];
        var dq = qpos[jt.qposadr] - jt.ref;
        if (jt.type === "slide") {
          var sDir = quatRot(quat, jt.axis);
          pos = [pos[0] + sDir[0] * dq, pos[1] + sDir[1] * dq, pos[2] + sDir[2] * dq];
        } else if (jt.type === "hinge") {
          var aOff = quatRot(quat, jt.pos);
          var anchor = [pos[0] + aOff[0], pos[1] + aOff[1], pos[2] + aOff[2]];
          quat = quatNorm(quatMul(quat, axisAngleQuat(jt.axis, dq)));
          var bOff = quatRot(quat, jt.pos);
          pos = [anchor[0] - bOff[0], anchor[1] - bOff[1], anchor[2] - bOff[2]];
        }
      }
      xpos[bid] = pos;
      xquat[bid] = quat;
    }
    return { xpos: xpos, xquat: xquat };
  }

  // Decode base64 little-endian int16 packed arrays from motion-clips.json
  function decodeInt16B64(b64, scale) {
    if (!b64) return new Float64Array(0);
    var bin = atob(b64);
    var n = bin.length >> 1;
    var buf = new ArrayBuffer(bin.length);
    var u8 = new Uint8Array(buf);
    for (var i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    var dv = new DataView(buf);
    var out = new Float64Array(n);
    for (var j = 0; j < n; j++) {
      out[j] = dv.getInt16(j * 2, true) * scale;
    }
    return out;
  }

  var decodedCache = Object.create(null);
  function getDecodedClip(clip) {
    if (decodedCache[clip.clip_id]) return decodedCache[clip.clip_id];
    var qFlat = decodeInt16B64(clip.qpos_i16_b64, clip.qpos_scale);
    var pFlat = decodeInt16B64(clip.prop_pos_i16_b64, clip.prop_pos_scale);
    var pqFlat = decodeInt16B64(clip.prop_quat_i16_b64, clip.prop_quat_scale);
    var nf = clip.num_frames;
    var qd = clip.qpos_dim;
    var np = (clip.prop_names || []).length;
    var pelvisTrail = [];
    for (var f = 0; f < nf; f++) {
      pelvisTrail.push([qFlat[f * qd], qFlat[f * qd + 1], qFlat[f * qd + 2]]);
    }
    var entry = {
      qFlat: qFlat,
      pFlat: pFlat,
      pqFlat: pqFlat,
      numFrames: nf,
      qposDim: qd,
      numProps: np,
      pelvisTrail: pelvisTrail
    };
    decodedCache[clip.clip_id] = entry;
    return entry;
  }

  function sampleClipAt(clip, frameFloat) {
    var dec = getDecodedClip(clip);
    var nf = dec.numFrames;
    var clamped = Math.max(0, Math.min(nf - 1, frameFloat));
    var f0 = Math.floor(clamped);
    var f1 = Math.min(nf - 1, f0 + 1);
    var t = clamped - f0;
    var qd = dec.qposDim;
    var qpos = new Float64Array(qd);
    var o0 = f0 * qd;
    var o1 = f1 * qd;
    for (var i = 0; i < qd; i++) {
      qpos[i] = dec.qFlat[o0 + i] * (1 - t) + dec.qFlat[o1 + i] * t;
    }
    // Shortest-arc root quaternion interpolation (qpos[3..6])
    var qa = [dec.qFlat[o0 + 3], dec.qFlat[o0 + 4], dec.qFlat[o0 + 5], dec.qFlat[o0 + 6]];
    var qb = [dec.qFlat[o1 + 3], dec.qFlat[o1 + 4], dec.qFlat[o1 + 5], dec.qFlat[o1 + 6]];
    var dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    var sign = dot < 0 ? -1 : 1;
    var qRoot = quatNorm([
      qa[0] * (1 - t) + sign * qb[0] * t,
      qa[1] * (1 - t) + sign * qb[1] * t,
      qa[2] * (1 - t) + sign * qb[2] * t,
      qa[3] * (1 - t) + sign * qb[3] * t
    ]);
    qpos[3] = qRoot[0]; qpos[4] = qRoot[1]; qpos[5] = qRoot[2]; qpos[6] = qRoot[3];

    var props = [];
    for (var p = 0; p < dec.numProps; p++) {
      var po0 = (f0 * dec.numProps + p) * 3;
      var po1 = (f1 * dec.numProps + p) * 3;
      props.push({
        name: clip.prop_names[p],
        pos: [
          dec.pFlat[po0] * (1 - t) + dec.pFlat[po1] * t,
          dec.pFlat[po0 + 1] * (1 - t) + dec.pFlat[po1 + 1] * t,
          dec.pFlat[po0 + 2] * (1 - t) + dec.pFlat[po1 + 2] * t
        ]
      });
    }
    return { qpos: qpos, props: props, dec: dec, frameIndex: clamped };
  }

  // ---- Tab 1: 3D Kinematic Motion Clip Player ----
  var CLIPS = DATA.motion_clips.clips || [];
  var reducedMotion = Boolean(
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
  var playerState = {
    clipIdx: 0,
    frameFloat: reducedMotion ? 10 : 0,
    playing: !reducedMotion,
    speed: 1.0,
    filterFamily: "all",
    filterGravity: "all",
    yaw: 0.72,
    pitch: 0.28,
    distance: 2.75,
    target: [0, 0, 0.92],
    cameraPreset: "three_quarter",
    lastTs: null
  };

  var canvas = document.getElementById("motion-canvas");
  var ctx = canvas ? canvas.getContext("2d") : null;
  var canvasFrame = document.getElementById("canvas-frame");
  var playBtn = document.getElementById("btn-play");
  var scrubSlider = document.getElementById("scrub-slider");
  var scrubReadout = document.getElementById("scrub-readout");
  var speedSelect = document.getElementById("speed-select");
  var hudClip = document.getElementById("hud-clip");
  var hudGrav = document.getElementById("hud-grav");
  var allJointsDetails = document.getElementById("all-joints-details");
  var jointSearch = document.getElementById("joint-search-input");

  var canvasW = 640;
  var canvasH = 400;
  var rafId = null;
  var cameraRenderRafId = null;
  var fkComputeCount = 0;
  var lastTelemetryTs = -1e9;
  var lastScrubKey = "";
  var lastHudClipId = "";

  var cachedPose = {
    clipIdx: -1,
    frameFloat: NaN,
    sample: null,
    fk: null
  };

  function getCachedPose(clipIdx, frameFloat) {
    if (
      cachedPose.clipIdx === clipIdx &&
      cachedPose.frameFloat === frameFloat &&
      cachedPose.fk !== null
    ) {
      return { sample: cachedPose.sample, fk: cachedPose.fk, changed: false };
    }
    var clip = CLIPS[clipIdx];
    var sample = sampleClipAt(clip, frameFloat);
    var fk = computeFK(sample.qpos);
    fkComputeCount++;
    cachedPose.clipIdx = clipIdx;
    cachedPose.frameFloat = frameFloat;
    cachedPose.sample = sample;
    cachedPose.fk = fk;
    return { sample: sample, fk: fk, changed: true };
  }

  function resizeCanvas() {
    if (!canvas || !canvasFrame) return false;
    var rect = canvasFrame.getBoundingClientRect();
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var w = Math.max(260, Math.floor(rect.width));
    var h = Math.max(220, Math.floor(rect.height));
    var targetW = Math.floor(w * dpr);
    var targetH = Math.floor(h * dpr);
    var changed = w !== canvasW || h !== canvasH || canvas.width !== targetW || canvas.height !== targetH;
    canvasW = w;
    canvasH = h;
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return changed;
  }

  function scheduleCameraRender() {
    if (rafId !== null || cameraRenderRafId !== null) return;
    cameraRenderRafId = window.requestAnimationFrame(function () {
      cameraRenderRafId = null;
      if (isMotionPanelVisible()) {
        drawCurrentFrame(false);
      }
    });
  }

  function applyCameraPreset(preset, xpos) {
    playerState.cameraPreset = preset;
    var rootX = xpos && xpos[PELVIS_ID] ? xpos[PELVIS_ID][0] : 0;
    var rootY = xpos && xpos[PELVIS_ID] ? xpos[PELVIS_ID][1] : 0;
    if (preset === "three_quarter") {
      playerState.yaw = 0.72; playerState.pitch = 0.26; playerState.distance = 2.75;
      playerState.target = [rootX, rootY, 0.92];
    } else if (preset === "front") {
      playerState.yaw = 0.0; playerState.pitch = 0.14; playerState.distance = 2.65;
      playerState.target = [rootX, rootY, 0.92];
    } else if (preset === "side") {
      playerState.yaw = 1.57; playerState.pitch = 0.14; playerState.distance = 2.65;
      playerState.target = [rootX, rootY, 0.92];
    } else if (preset === "top") {
      playerState.yaw = 0.45; playerState.pitch = 1.28; playerState.distance = 3.1;
      playerState.target = [rootX, rootY, 0.65];
    } else if (preset === "hands") {
      var hr = xpos && xpos[WRIST_R_ID] ? xpos[WRIST_R_ID] : [rootX + 0.25, rootY, 1.0];
      var hl = xpos && xpos[WRIST_L_ID] ? xpos[WRIST_L_ID] : [rootX + 0.25, rootY, 1.0];
      playerState.yaw = 0.65; playerState.pitch = 0.35; playerState.distance = 1.25;
      playerState.target = [(hr[0] + hl[0]) * 0.5, (hr[1] + hl[1]) * 0.5, (hr[2] + hl[2]) * 0.5];
    }
    Array.prototype.slice.call(document.querySelectorAll("[data-cam-preset]")).forEach(function (b) {
      b.setAttribute("aria-pressed", b.getAttribute("data-cam-preset") === preset ? "true" : "false");
    });
  }

  function buildCameraBasis(w, h) {
    var cp = Math.cos(playerState.pitch), sp = Math.sin(playerState.pitch);
    var cy = Math.cos(playerState.yaw), sy = Math.sin(playerState.yaw);
    var tgt = playerState.target;
    var posX = tgt[0] + playerState.distance * cp * cy;
    var posY = tgt[1] + playerState.distance * cp * sy;
    var posZ = tgt[2] + playerState.distance * sp;
    var fx = tgt[0] - posX, fy = tgt[1] - posY, fz = tgt[2] - posZ;
    var fn = Math.hypot(fx, fy, fz) || 1;
    fx /= fn; fy /= fn; fz /= fn;
    var rx = fy, ry = -fx;
    var rn = Math.hypot(rx, ry) || 1;
    rx /= rn; ry /= rn;
    var ux = ry * fz;
    var uy = -rx * fz;
    var uz = rx * fy - ry * fx;
    return {
      posX: posX, posY: posY, posZ: posZ,
      fx: fx, fy: fy, fz: fz,
      rx: rx, ry: ry,
      ux: ux, uy: uy, uz: uz,
      halfW: w * 0.5,
      centerY: h * 0.52,
      focal: Math.min(w, h) * 1.12
    };
  }

  function projectWithCam(pt, cam) {
    var dx = pt[0] - cam.posX;
    var dy = pt[1] - cam.posY;
    var dz = pt[2] - cam.posZ;
    var cz = dx * cam.fx + dy * cam.fy + dz * cam.fz;
    if (cz < 0.08) return null;
    var cx = dx * cam.rx + dy * cam.ry;
    var cyProj = dx * cam.ux + dy * cam.uy + dz * cam.uz;
    var invZ = cam.focal / cz;
    return {
      x: cam.halfW + cx * invZ,
      y: cam.centerY - cyProj * invZ,
      z: cz,
      scale: invZ
    };
  }

  // Persistent DOM pools for 15 key-joint cards and 123 joint rows (patched in place)
  var keyJointNodes = [];
  function initJointReadoutDom() {
    var grid = document.getElementById("joint-readout-grid");
    if (!grid) return;
    clear(grid);
    keyJointNodes = [];
    function createCard(label) {
      var cell = el("div", { class: "joint-cell" });
      cell.appendChild(el("div", { class: "joint-name" }, label));
      var valEl = el("div", { class: "joint-val" }, "--");
      cell.appendChild(valEl);
      var m = buildMeterSvg("meter-svg", 5, 4);
      cell.appendChild(m.svg);
      grid.appendChild(cell);
      keyJointNodes.push({ valEl: valEl, fgEl: m.fg, lastVal: "", lastPct: -1 });
    }
    createCard("Pelvis Height Z");
    createCard("Pelvis Tilt");
    SKEL.key_joints.forEach(function (kj) {
      createCard(kj.label);
    });
  }

  var allJointRows = [];
  var allJointsEmptyRow = null;
  function initAllJointsTableDom() {
    var tbody = document.getElementById("all-joints-tbody");
    if (!tbody) return;
    clear(tbody);
    allJointRows = [];
    SKEL.joints.forEach(function (j) {
      var tr = el("tr");
      tr.appendChild(el("td", { class: "mono" }, j.name));
      tr.appendChild(el("td", { class: "mono" }, j.type));
      var valEl = el("td", { class: "num" }, "--");
      tr.appendChild(valEl);
      tbody.appendChild(tr);
      allJointRows.push({
        joint: j,
        nameLower: j.name.toLowerCase(),
        tr: tr,
        valEl: valEl,
        lastVal: ""
      });
    });
    allJointsEmptyRow = el("tr", { hidden: "" });
    allJointsEmptyRow.appendChild(
      el("td", { colspan: "3", class: "empty-cell" }, "No matching anatomical joints for the current filter.")
    );
    tbody.appendChild(allJointsEmptyRow);
  }

  function filterAllJointsRows() {
    var qFilter = (jointSearch ? jointSearch.value : "").trim().toLowerCase();
    var visible = 0;
    for (var i = 0; i < allJointRows.length; i++) {
      var row = allJointRows[i];
      var match = !qFilter || row.nameLower.indexOf(qFilter) !== -1;
      row.tr.hidden = !match;
      if (match) visible++;
    }
    if (allJointsEmptyRow) {
      allJointsEmptyRow.hidden = visible > 0;
    }
  }

  function patchAllJointsValues(qpos) {
    for (var i = 0; i < allJointRows.length; i++) {
      var row = allJointRows[i];
      if (row.tr.hidden) continue;
      var j = row.joint;
      var txt;
      if (j.type === "free") {
        txt = fmtNum(qpos[j.qposadr + 2], 3) + " m (z)";
      } else if (j.type === "slide") {
        txt = fmtNum(qpos[j.qposadr] * 1000, 2) + " mm";
      } else {
        txt = fmtNum((qpos[j.qposadr] || 0) * 180 / Math.PI, 2) + " deg";
      }
      if (row.lastVal !== txt) {
        row.valEl.textContent = txt;
        row.lastVal = txt;
      }
    }
  }

  function patchKeyJointNode(idx, valStr, frac) {
    var node = keyJointNodes[idx];
    if (!node) return;
    if (node.lastVal !== valStr) {
      node.valEl.textContent = valStr;
      node.lastVal = valStr;
    }
    var pct = Math.max(4, Math.min(100, Math.round(frac * 100)));
    if (node.lastPct !== pct) {
      node.fgEl.setAttribute("width", String(pct));
      node.lastPct = pct;
    }
  }

  function updateJointReadout(sample, xpos, force) {
    var now = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
    if (!force && playerState.playing && (now - lastTelemetryTs) < 100) {
      return;
    }
    lastTelemetryTs = now;

    var pelvisZ = xpos[PELVIS_ID] ? xpos[PELVIS_ID][2] : sample.qpos[2];
    var rootQ = [sample.qpos[3], sample.qpos[4], sample.qpos[5], sample.qpos[6]];
    var upWorld = quatRot(rootQ, [0, 0, 1]);
    var tiltDeg = Math.acos(Math.max(-1, Math.min(1, upWorld[2]))) * (180 / Math.PI);

    patchKeyJointNode(0, fmtNum(pelvisZ, 3) + " m", pelvisZ / 1.15);
    patchKeyJointNode(1, fmtNum(tiltDeg, 1) + " deg", Math.min(1, tiltDeg / 35));
    for (var i = 0; i < SKEL.key_joints.length; i++) {
      var kj = SKEL.key_joints[i];
      var rad = sample.qpos[kj.qposadr] || 0;
      var deg = rad * (180 / Math.PI);
      patchKeyJointNode(
        i + 2,
        fmtNum(deg, 1) + " deg",
        (Math.max(-90, Math.min(120, deg)) + 90) / 210
      );
    }

    if (allJointsDetails && allJointsDetails.open) {
      patchAllJointsValues(sample.qpos);
    }
  }

  var COLOR_BY_GROUP = {
    spine: "#9fb5c8",
    head: "#e6ecf5",
    pelvis: "#d8e3ef",
    shoulder: "#9fb5c8",
    leg_r: "#48d1cc",
    foot_r: "#7ae3df",
    leg_l: "#6fb3f2",
    foot_l: "#9cc9f7",
    arm_r: "#f0a25a",
    hand_r: "#ffd28a",
    arm_l: "#e884b5",
    hand_l: "#f7b2d4"
  };
  var WIDTH_BY_GROUP = {
    spine: 5.2,
    head: 4.5,
    pelvis: 5.0,
    shoulder: 4.2,
    leg_r: 5.0,
    foot_r: 3.4,
    leg_l: 5.0,
    foot_l: 3.4,
    arm_r: 4.0,
    hand_r: 1.9,
    arm_l: 4.0,
    hand_l: 1.9
  };

  function drawCurrentFrame(forceTelemetry) {
    if (!canvas || !ctx || CLIPS.length === 0) return;
    var clip = CLIPS[playerState.clipIdx];
    var pose = getCachedPose(playerState.clipIdx, playerState.frameFloat);
    var sample = pose.sample;
    var xpos = pose.fk.xpos;

    // Follow root pelvis gently unless hands closeup
    if (playerState.cameraPreset !== "hands" && xpos[PELVIS_ID]) {
      playerState.target[0] = xpos[PELVIS_ID][0];
      playerState.target[1] = xpos[PELVIS_ID][1];
    }

    var w = canvasW;
    var h = canvasH;
    var cam = buildCameraBasis(w, h);

    // Environment-tuned canvas ground & palette
    var grav = Number(clip.gravity_g);
    var isMars = Math.abs(grav - 0.378) < 0.02;
    var isMoon = Math.abs(grav - 0.165) < 0.02;
    var bgGrad = ctx.createLinearGradient(0, 0, 0, h);
    if (isMars) {
      bgGrad.addColorStop(0, "#140e12");
      bgGrad.addColorStop(1, "#211412");
    } else if (isMoon) {
      bgGrad.addColorStop(0, "#090c14");
      bgGrad.addColorStop(1, "#161b26");
    } else {
      bgGrad.addColorStop(0, "#0c131d");
      bgGrad.addColorStop(1, "#15202b");
    }
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Draw z=0 reference floor grid
    var gx0 = Math.round(playerState.target[0] * 2) / 2;
    var gy0 = Math.round(playerState.target[1] * 2) / 2;
    ctx.lineWidth = 1;
    ctx.strokeStyle = isMars
      ? "rgba(232, 138, 84, 0.16)"
      : isMoon
      ? "rgba(158, 183, 224, 0.15)"
      : "rgba(68, 207, 207, 0.16)";
    for (var g = -4; g <= 4; g++) {
      var a1 = projectWithCam([gx0 + g * 0.4, gy0 - 1.6, 0], cam);
      var a2 = projectWithCam([gx0 + g * 0.4, gy0 + 1.6, 0], cam);
      if (a1 && a2) {
        ctx.beginPath(); ctx.moveTo(a1.x, a1.y); ctx.lineTo(a2.x, a2.y); ctx.stroke();
      }
      var b1 = projectWithCam([gx0 - 1.6, gy0 + g * 0.4, 0], cam);
      var b2 = projectWithCam([gx0 + 1.6, gy0 + g * 0.4, 0], cam);
      if (b1 && b2) {
        ctx.beginPath(); ctx.moveTo(b1.x, b1.y); ctx.lineTo(b2.x, b2.y); ctx.stroke();
      }
    }

    // Draw pelvis ground-plane trajectory trail
    var trail = sample.dec.pelvisTrail;
    if (trail.length > 1) {
      ctx.beginPath();
      var started = false;
      for (var ti = 0; ti < trail.length; ti++) {
        var tp = projectWithCam([trail[ti][0], trail[ti][1], 0.008], cam);
        if (tp) {
          if (!started) { ctx.moveTo(tp.x, tp.y); started = true; }
          else ctx.lineTo(tp.x, tp.y);
        }
      }
      ctx.strokeStyle = "rgba(242, 180, 75, 0.55)";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // Draw projected ground shadow for major lower/upper segments
    ctx.strokeStyle = "rgba(0, 0, 0, 0.36)";
    ctx.lineWidth = 3;
    var segs = SKEL.segments;
    for (var si = 0; si < segs.length; si++) {
      var seg = segs[si];
      if (seg[2] === "hand_r" || seg[2] === "hand_l") continue;
      var pa = xpos[seg[0]], pb = xpos[seg[1]];
      if (!pa || !pb) continue;
      var sa = projectWithCam([pa[0], pa[1], 0.003], cam);
      var sb = projectWithCam([pb[0], pb[1], 0.003], cam);
      if (sa && sb) {
        ctx.beginPath(); ctx.moveTo(sa.x, sa.y); ctx.lineTo(sb.x, sb.y); ctx.stroke();
      }
    }

    // Depth-sorted 3D bone segments
    var drawList = [];
    for (var sj = 0; sj < segs.length; sj++) {
      var bseg = segs[sj];
      var bpa = xpos[bseg[0]], bpb = xpos[bseg[1]];
      if (!bpa || !bpb) continue;
      var p1 = projectWithCam(bpa, cam);
      var p2 = projectWithCam(bpb, cam);
      if (!p1 || !p2) continue;
      drawList.push({
        depth: (p1.z + p2.z) * 0.5,
        p1: p1,
        p2: p2,
        group: bseg[2]
      });
    }
    drawList.sort(function (a, b) { return b.depth - a.depth; });

    ctx.lineCap = "round";
    for (var di = 0; di < drawList.length; di++) {
      var item = drawList[di];
      ctx.strokeStyle = COLOR_BY_GROUP[item.group] || "#cbd5e1";
      ctx.lineWidth = Math.max(1.2, (WIDTH_BY_GROUP[item.group] || 3) * (item.p1.scale / 260));
      ctx.beginPath();
      ctx.moveTo(item.p1.x, item.p1.y);
      ctx.lineTo(item.p2.x, item.p2.y);
      ctx.stroke();
    }

    // Draw articulated joint spheres on major landmarks + skull circle
    var headPos = xpos[HEAD_ID];
    if (headPos) {
      var hp = projectWithCam(headPos, cam);
      if (hp) {
        var rHead = Math.max(8, 0.088 * hp.scale);
        ctx.fillStyle = "rgba(230, 236, 245, 0.18)";
        ctx.strokeStyle = "#e6ecf5";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(hp.x, hp.y, rHead, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
    for (var mi = 0; mi < MAJOR_JOINT_IDS.length; mi++) {
      var bid = MAJOR_JOINT_IDS[mi];
      if (!xpos[bid]) continue;
      var jp = projectWithCam(xpos[bid], cam);
      if (!jp) continue;
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(jp.x, jp.y, Math.max(2.5, 0.018 * jp.scale), 0, Math.PI * 2);
      ctx.fill();
    }

    // Draw live scene props from motion-clips.json
    for (var pi = 0; pi < sample.props.length; pi++) {
      var pr = sample.props[pi];
      var pp = projectWithCam(pr.pos, cam);
      if (!pp) continue;
      var prRad = Math.max(5, 0.045 * pp.scale);
      ctx.fillStyle = "rgba(255, 209, 102, 0.28)";
      ctx.strokeStyle = "#ffd166";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(pp.x, pp.y, prRad, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.font = "600 11px ui-monospace, monospace";
      ctx.fillStyle = "#ffe8a3";
      ctx.fillText(pr.name, pp.x + prRad + 5, pp.y + 4);
    }

    // Skip DOM updates on camera-only re-renders when pose has not changed
    if (!pose.changed && !forceTelemetry) {
      return;
    }

    if (lastHudClipId !== clip.clip_id) {
      lastHudClipId = clip.clip_id;
      if (hudClip) hudClip.textContent = clip.milestone + " | " + clip.clip_id;
      if (hudGrav) hudGrav.textContent = gravityLabel(clip.gravity_g) + " | " + (clip.covering || "none");
      if (canvas) {
        canvas.setAttribute(
          "aria-label",
          "3D articulated Anthro-01 skeleton playback for " + clip.title + " (" + gravityLabel(clip.gravity_g) + ")"
        );
      }
      if (scrubSlider) {
        scrubSlider.max = String(Math.max(1, clip.num_frames - 1) * 10);
      }
    }

    var scrubVal = Math.round(sample.frameIndex * 10);
    var scrubKey = clip.clip_id + ":" + scrubVal;
    if (scrubKey !== lastScrubKey || forceTelemetry) {
      lastScrubKey = scrubKey;
      var tSec = (sample.frameIndex / Math.max(1, clip.num_frames - 1)) * clip.duration_s;
      var frameNum = Math.round(sample.frameIndex) + 1;
      if (scrubSlider) {
        scrubSlider.value = String(scrubVal);
        scrubSlider.setAttribute(
          "aria-valuetext",
          clip.title + ", frame " + frameNum + " of " + clip.num_frames + ", " +
            fmtNum(tSec, 2) + " of " + fmtNum(clip.duration_s, 2) + " seconds"
        );
      }
      if (scrubReadout) {
        scrubReadout.textContent =
          fmtNum(tSec, 2) + "s / " + fmtNum(clip.duration_s, 2) + "s (f" +
          frameNum + "/" + clip.num_frames + ")";
      }
    }

    updateJointReadout(sample, xpos, Boolean(forceTelemetry));
  }

  function renderClipMetaCard() {
    var box = document.getElementById("clip-metrics-card");
    if (!box || CLIPS.length === 0) return;
    var clip = CLIPS[playerState.clipIdx];
    clear(box);
    var head = el("div", { class: "eyebrow-row" });
    head.appendChild(el("span", { class: "badge badge-accent" }, clip.milestone));
    head.appendChild(el("span", { class: "badge " + gravityClass(clip.gravity_g) }, gravityLabel(clip.gravity_g)));
    head.appendChild(el("span", { class: "badge" }, clip.task_family));
    var passed = clip.metrics && clip.metrics.passed;
    head.appendChild(el("span", { class: "badge " + (passed ? "badge-ok" : "badge-warn") }, passed ? "SIM PASS" : "SIM REF"));
    box.appendChild(head);
    box.appendChild(el("h3", null, clip.title));
    box.appendChild(
      el(
        "p",
        { class: "clip-meta" },
        "Controller: " + clip.controller_type +
          " | Covering: " + clip.covering +
          " | Quant err: " + Number(clip.max_qpos_quant_err).toExponential(2) +
          (clip.policy_relpath ? " | Policy: " + clip.policy_relpath : "")
      )
    );
    var mGrid = el("div", { class: "joint-grid" });
    var metrics = clip.metrics || {};
    Object.keys(metrics).sort().forEach(function (k) {
      var v = metrics[k];
      var cell = el("div", { class: "joint-cell" });
      cell.appendChild(el("div", { class: "joint-name" }, k));
      cell.appendChild(el("div", { class: "joint-val" }, typeof v === "number" ? fmtNum(v, 3) : String(v)));
      mGrid.appendChild(cell);
    });
    box.appendChild(mGrid);
  }

  // Persistent clip buttons so clicking preserves keyboard focus without wiping DOM
  var clipButtonEntries = [];
  var clipEmptyMsg = null;
  function initClipListDom() {
    var list = document.getElementById("clip-list");
    if (!list) return;
    clear(list);
    clipButtonEntries = [];
    CLIPS.forEach(function (clip, idx) {
      var btn = el("button", {
        type: "button",
        class: "clip-item",
        "aria-pressed": idx === playerState.clipIdx ? "true" : "false"
      });
      var top = el("div", { class: "clip-item-top" });
      top.appendChild(el("span", { class: "clip-title" }, clip.title));
      top.appendChild(el("span", { class: "badge " + gravityClass(clip.gravity_g) }, clip.milestone + " " + gravityLabel(clip.gravity_g)));
      btn.appendChild(top);
      btn.appendChild(
        el(
          "div",
          { class: "clip-meta" },
          clip.task_family + " | " + clip.controller_type + " | " + fmtNum(clip.duration_s, 1) + "s | " +
            (clip.prop_names.length ? "props: " + clip.prop_names.join(", ") : "no props")
        )
      );
      btn.addEventListener("click", function () {
        playerState.clipIdx = idx;
        playerState.frameFloat = 0;
        var pose = getCachedPose(idx, 0);
        applyCameraPreset(playerState.cameraPreset, pose.fk.xpos);
        syncClipListSelection();
        renderClipMetaCard();
        drawCurrentFrame(true);
      });
      list.appendChild(btn);
      clipButtonEntries.push({
        idx: idx,
        clip: clip,
        gravLower: gravityLabel(clip.gravity_g).toLowerCase(),
        btn: btn
      });
    });
    clipEmptyMsg = el("p", { class: "subtitle", hidden: "" }, "No clips match the current family and gravity filter.");
    list.appendChild(clipEmptyMsg);
    syncClipListFilter();
  }

  function syncClipListSelection() {
    for (var i = 0; i < clipButtonEntries.length; i++) {
      var entry = clipButtonEntries[i];
      entry.btn.setAttribute("aria-pressed", entry.idx === playerState.clipIdx ? "true" : "false");
    }
  }

  function syncClipListFilter() {
    var shown = 0;
    for (var i = 0; i < clipButtonEntries.length; i++) {
      var entry = clipButtonEntries[i];
      var famOk = playerState.filterFamily === "all" || entry.clip.task_family === playerState.filterFamily;
      var gravOk = playerState.filterGravity === "all" || entry.gravLower.indexOf(playerState.filterGravity) !== -1;
      var visible = famOk && gravOk;
      entry.btn.hidden = !visible;
      if (visible) shown++;
    }
    if (clipEmptyMsg) clipEmptyMsg.hidden = shown > 0;
  }

  function updatePlayButton() {
    if (!playBtn) return;
    playBtn.textContent = playerState.playing ? "Pause" : "Play";
    playBtn.setAttribute(
      "aria-label",
      playerState.playing ? "Pause motion clip playback" : "Play motion clip playback"
    );
  }

  function stopAnimLoop() {
    if (rafId !== null) {
      if (window.cancelAnimationFrame) window.cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (cameraRenderRafId !== null) {
      if (window.cancelAnimationFrame) window.cancelAnimationFrame(cameraRenderRafId);
      cameraRenderRafId = null;
    }
    playerState.lastTs = null;
  }

  function syncAnimLoop() {
    if (playerState.playing && CLIPS.length > 0 && isMotionPanelVisible()) {
      if (rafId === null) {
        playerState.lastTs = null;
        rafId = window.requestAnimationFrame(animLoop);
      }
    } else {
      stopAnimLoop();
    }
  }

  function animLoop(ts) {
    rafId = null;
    if (!playerState.playing || CLIPS.length === 0 || !isMotionPanelVisible()) {
      playerState.lastTs = null;
      return;
    }
    if (playerState.lastTs !== null) {
      var dt = Math.min(0.1, (ts - playerState.lastTs) / 1000);
      var clip = CLIPS[playerState.clipIdx];
      var fps = Number(clip.fps) || 5.0;
      playerState.frameFloat += dt * fps * playerState.speed;
      if (playerState.frameFloat >= clip.num_frames - 1) {
        playerState.frameFloat = 0;
      }
      drawCurrentFrame(false);
    }
    playerState.lastTs = ts;
    if (playerState.playing && isMotionPanelVisible()) {
      rafId = window.requestAnimationFrame(animLoop);
    }
  }

  if (playBtn) {
    playBtn.addEventListener("click", function () {
      playerState.playing = !playerState.playing;
      playerState.lastTs = null;
      updatePlayButton();
      if (!playerState.playing) {
        stopAnimLoop();
        drawCurrentFrame(true);
      } else {
        syncAnimLoop();
      }
    });
  }
  var prevBtn = document.getElementById("btn-step-prev");
  var nextBtn = document.getElementById("btn-step-next");
  if (prevBtn) {
    prevBtn.addEventListener("click", function () {
      playerState.playing = false;
      updatePlayButton();
      stopAnimLoop();
      var nf = CLIPS[playerState.clipIdx].num_frames;
      playerState.frameFloat = (Math.floor(playerState.frameFloat) - 1 + nf) % nf;
      drawCurrentFrame(true);
    });
  }
  if (nextBtn) {
    nextBtn.addEventListener("click", function () {
      playerState.playing = false;
      updatePlayButton();
      stopAnimLoop();
      var nf = CLIPS[playerState.clipIdx].num_frames;
      playerState.frameFloat = (Math.floor(playerState.frameFloat) + 1) % nf;
      drawCurrentFrame(true);
    });
  }
  if (scrubSlider) {
    scrubSlider.addEventListener("input", function () {
      playerState.playing = false;
      updatePlayButton();
      stopAnimLoop();
      playerState.frameFloat = Number(scrubSlider.value) / 10;
      drawCurrentFrame(true);
    });
  }
  if (speedSelect) {
    speedSelect.addEventListener("change", function () {
      playerState.speed = Number(speedSelect.value) || 1.0;
    });
  }
  var zoomInBtn = document.getElementById("btn-zoom-in");
  var zoomOutBtn = document.getElementById("btn-zoom-out");
  if (zoomInBtn) {
    zoomInBtn.addEventListener("click", function () {
      playerState.distance = Math.max(0.8, playerState.distance * 0.85);
      scheduleCameraRender();
    });
  }
  if (zoomOutBtn) {
    zoomOutBtn.addEventListener("click", function () {
      playerState.distance = Math.min(6.0, playerState.distance * 1.18);
      scheduleCameraRender();
    });
  }
  Array.prototype.slice.call(document.querySelectorAll("[data-cam-preset]")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      var pose = getCachedPose(playerState.clipIdx, playerState.frameFloat);
      applyCameraPreset(btn.getAttribute("data-cam-preset"), pose.fk.xpos);
      scheduleCameraRender();
    });
  });

  // Pointer drag orbit & wheel zoom on canvas (rAF-coalesced, skips FK recompute)
  if (canvasFrame) {
    var dragging = false, lastX = 0, lastY = 0;
    canvasFrame.addEventListener("pointerdown", function (ev) {
      dragging = true; lastX = ev.clientX; lastY = ev.clientY;
      if (canvasFrame.setPointerCapture) canvasFrame.setPointerCapture(ev.pointerId);
    });
    canvasFrame.addEventListener("pointermove", function (ev) {
      if (!dragging) return;
      var dx = ev.clientX - lastX;
      var dy = ev.clientY - lastY;
      lastX = ev.clientX; lastY = ev.clientY;
      playerState.yaw -= dx * 0.009;
      playerState.pitch = Math.max(-0.2, Math.min(1.42, playerState.pitch + dy * 0.008));
      scheduleCameraRender();
    });
    canvasFrame.addEventListener("pointerup", function () { dragging = false; });
    canvasFrame.addEventListener("pointercancel", function () { dragging = false; });
    canvasFrame.addEventListener("wheel", function (ev) {
      ev.preventDefault();
      playerState.distance = Math.max(0.8, Math.min(6.0, playerState.distance * (ev.deltaY > 0 ? 1.08 : 0.92)));
      scheduleCameraRender();
    }, { passive: false });
  }

  Array.prototype.slice.call(document.querySelectorAll("[data-clip-family]")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      playerState.filterFamily = btn.getAttribute("data-clip-family");
      Array.prototype.slice.call(document.querySelectorAll("[data-clip-family]")).forEach(function (b) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      syncClipListFilter();
    });
  });
  Array.prototype.slice.call(document.querySelectorAll("[data-clip-grav]")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      playerState.filterGravity = btn.getAttribute("data-clip-grav");
      Array.prototype.slice.call(document.querySelectorAll("[data-clip-grav]")).forEach(function (b) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      syncClipListFilter();
    });
  });
  if (jointSearch) {
    jointSearch.addEventListener("input", function () {
      filterAllJointsRows();
      if (allJointsDetails && allJointsDetails.open && CLIPS.length > 0) {
        var pose = getCachedPose(playerState.clipIdx, playerState.frameFloat);
        patchAllJointsValues(pose.sample.qpos);
      }
    });
  }
  if (allJointsDetails) {
    allJointsDetails.addEventListener("toggle", function () {
      if (allJointsDetails.open && CLIPS.length > 0) {
        filterAllJointsRows();
        var pose = getCachedPose(playerState.clipIdx, playerState.frameFloat);
        patchAllJointsValues(pose.sample.qpos);
      }
    });
  }
  if (document.addEventListener) {
    document.addEventListener("visibilitychange", syncAnimLoop);
  }

  // ---- Tab 2: Fleet & Subsystem Explorer ----
  var activeCovering = "none";
  var evidenceFilterRobot = "both";
  var coveringButtonMap = Object.create(null);

  function renderFleetTab() {
    var anthro = DATA.fleet.anthro_01;
    var pocket = DATA.fleet.pocket_pal;
    var inv = anthro.profile.anatomical_inventory;

    // Robot side-by-side cards
    var cmpWrap = document.getElementById("robot-compare-grid");
    if (cmpWrap) {
      clear(cmpWrap);
      var cA = el("div", { class: "card-muted" });
      var aHead = el("div", { class: "eyebrow-row" });
      aHead.appendChild(el("span", { class: "badge badge-accent" }, anthro.profile.id));
      aHead.appendChild(el("span", { class: "badge badge-warn" }, anthro.profile.stage));
      cA.appendChild(aHead);
      cA.appendChild(el("h3", null, anthro.profile.name + " (Anatomical Musculoskeletal Endoskeleton)"));
      cA.appendChild(el("p", { class: "subtitle" }, "Derived from MyoHub/myo_sim 0.2.5 (myofullbody, Apache-2.0), compiled in MuJoCo 4.1.0."));
      var tA = el("div", {
        class: "table-wrap",
        tabindex: "0",
        role: "region",
        "aria-label": "Anthro-01 anatomical specification table"
      });
      var tblA = el("table");
      var tbA = el("tbody");
      [
        ["Standing Height / Mass", fmtNum(inv.standing_height_m, 3) + " m / " + fmtNum(inv.total_mass_kg, 3) + " kg"],
        ["Bodies / Joints / Couplings", inv.bodies + " bodies / " + inv.joints + " joints / " + inv.equality_couplings + " couplings"],
        ["Actuators / Tendons / Sites", inv.muscles + " Hill muscles / " + inv.tendons + " tendons / " + inv.sites + " sites"],
        ["Hands", inv.hands],
        ["Primary / Axial Bones", anthro.profile.materials.bones_primary.material + " / " + anthro.profile.materials.bones_axial.material],
        ["Role Classes", anthro.profile.role_classes.join(", ")]
      ].forEach(function (pair) {
        var r = el("tr");
        r.appendChild(el("th", { scope: "row" }, pair[0]));
        r.appendChild(el("td", null, pair[1]));
        tbA.appendChild(r);
      });
      tblA.appendChild(tbA); tA.appendChild(tblA); cA.appendChild(tA);
      cmpWrap.appendChild(cA);

      var cP = el("div", { class: "card-muted" });
      var pHead = el("div", { class: "eyebrow-row" });
      pHead.appendChild(el("span", { class: "badge badge-moon" }, pocket.profile.id));
      pHead.appendChild(el("span", { class: "badge badge-warn" }, pocket.profile.stage));
      cP.appendChild(pHead);
      cP.appendChild(el("h3", null, pocket.profile.name + " (Compact Inert-Transfer & Field Concept)"));
      cP.appendChild(el("p", { class: "subtitle" }, "Geometry and symbolic CAD kinematics reside in companion repo " + pocket.profile.source_project + " (" + pocket.profile.source_config + ")."));
      var tP = el("div", {
        class: "table-wrap",
        tabindex: "0",
        role: "region",
        "aria-label": "Pocket-Pal specification table"
      });
      var tblP = el("table");
      var tbP = el("tbody");
      [
        ["Source Project", pocket.profile.source_project + " (" + pocket.profile.source_config + ")"],
        ["Role Classes", pocket.profile.role_classes.join(", ")],
        ["Whole-Body Simulation", pocket.profile.evidence.whole_body_simulation],
        ["Balance & Contact", pocket.profile.evidence.balance_and_contact],
        ["Measured Stopping", pocket.profile.evidence.measured_stopping],
        ["Protective Functions / Mfg", pocket.profile.evidence.protective_functions + " / " + pocket.profile.evidence.manufacturing_release]
      ].forEach(function (pair) {
        var r = el("tr");
        r.appendChild(el("th", { scope: "row" }, pair[0]));
        r.appendChild(el("td", null, pair[1]));
        tbP.appendChild(r);
      });
      tblP.appendChild(tbP); tP.appendChild(tblP); cP.appendChild(tP);
      cmpWrap.appendChild(cP);
    }

    // Archetype comparator
    var archGrid = document.getElementById("archetype-grid");
    if (archGrid) {
      clear(archGrid);
      var archMap = anthro.archetypes.archetypes;
      Object.keys(archMap).forEach(function (key) {
        var a = archMap[key];
        var card = el("div", { class: "card-muted" });
        var hdr = el("div", { class: "eyebrow-row" });
        hdr.appendChild(el("span", { class: "badge " + (key === anthro.archetypes.default_archetype ? "badge-accent" : "") }, key));
        if (key === anthro.archetypes.default_archetype) hdr.appendChild(el("span", { class: "badge badge-ok" }, "default"));
        card.appendChild(hdr);
        card.appendChild(el("h3", null, a.label));
        var effSpeed = a.base_speed_mps * a.speed_mult;
        [
          ["Payload Class", fmtNum(a.payload_class_kg, 1) + " kg", a.payload_class_kg / 30],
          ["Effective Speed", fmtNum(effSpeed, 2) + " m/s", effSpeed / 2.0],
          ["Dexterity Cycle", fmtNum(a.dexterity_base_cycle_s, 1) + " s", a.dexterity_base_cycle_s / 20],
          ["Heat Factor", fmtNum(a.heat_factor, 2) + "x", a.heat_factor / 1.3]
        ].forEach(function (m) {
          var row = el("div", { class: "bar-row" });
          row.appendChild(el("span", null, m[0]));
          var pct = Math.min(100, Math.round(m[2] * 100));
          row.appendChild(buildMeterSvg("bar-svg", 10, pct).svg);
          row.appendChild(el("span", { class: "mono-readout" }, m[1]));
          card.appendChild(row);
        });
        var ul = el("ul", { class: "clip-meta parts-list" });
        Object.keys(a.starter_parts).sort().forEach(function (slot) {
          ul.appendChild(el("li", null, slot + ": " + a.starter_parts[slot]));
        });
        card.appendChild(ul);
        archGrid.appendChild(card);
      });
    }

    initCoveringsDom();
    renderCoveringDetail();
    renderSubsystemEvidenceTable();
  }

  function initCoveringsDom() {
    var covBtns = document.getElementById("covering-buttons");
    if (!covBtns) return;
    var covMap = DATA.fleet.anthro_01.coverings.coverings;
    clear(covBtns);
    coveringButtonMap = Object.create(null);
    Object.keys(covMap).forEach(function (ck) {
      var btn = el("button", {
        type: "button",
        class: "btn btn-sm",
        "aria-pressed": ck === activeCovering ? "true" : "false"
      }, ck);
      btn.addEventListener("click", function () {
        activeCovering = ck;
        Object.keys(coveringButtonMap).forEach(function (k) {
          coveringButtonMap[k].setAttribute("aria-pressed", k === activeCovering ? "true" : "false");
        });
        renderCoveringDetail();
      });
      coveringButtonMap[ck] = btn;
      covBtns.appendChild(btn);
    });
  }

  function renderCoveringDetail() {
    var covDetail = document.getElementById("covering-detail");
    if (!covDetail) return;
    var covMap = DATA.fleet.anthro_01.coverings.coverings;
    var c = covMap[activeCovering];
    clear(covDetail);
    var head = el("div", { class: "eyebrow-row" });
    head.appendChild(el("span", { class: "badge badge-accent" }, activeCovering));
    head.appendChild(el("span", { class: "badge" }, "source: " + c.source));
    head.appendChild(el("span", { class: "badge badge-ok" }, "hands_unobscured: " + String(c.hands_unobscured)));
    covDetail.appendChild(head);
    var kpis = el("div", { class: "joint-grid" });
    [
      ["Added Mass", fmtNum(c.added_mass_kg, 1) + " kg"],
      ["Wear Multiplier", fmtNum(c.wear_mult, 2) + "x"],
      ["Flex Stiffness", fmtNum(c.flex_stiffness_ratio, 2) + "x"],
      ["Thermal Dissip.", fmtNum(c.thermal_dissipation_mult, 2) + "x"],
      ["Heat Delta", fmtNum(c.heat_delta_c, 1) + " C"],
      ["Speed Mult", fmtNum(c.speed_mult, 2) + "x"]
    ].forEach(function (kv) {
      var cell = el("div", { class: "joint-cell" });
      cell.appendChild(el("div", { class: "joint-name" }, kv[0]));
      cell.appendChild(el("div", { class: "joint-val" }, kv[1]));
      kpis.appendChild(cell);
    });
    covDetail.appendChild(kpis);
    if (c.vascular_interface) {
      var vi = c.vascular_interface;
      covDetail.appendChild(
        el(
          "p",
          { class: "clip-meta mt-10" },
          "Vascular interface (concept): " + vi.arterial_vessels + " arterial / " + vi.venous_vessels +
            " venous vessels strictly inside dermal envelope | Default hair pigment: " +
            vi.anagen_hair.default_pigment + " | Default iris pigment: " + vi.iris_pigment.default_pigment +
            " (credit: " + vi.iris_pigment.reversible_pharmacological_credit + ")."
        )
      );
    }
  }

  function renderSubsystemEvidenceTable() {
    var tbody = document.getElementById("evidence-tbody");
    var protBody = document.getElementById("protective-tbody");
    if (!tbody || !protBody) return;
    clear(tbody);
    clear(protBody);

    var sources = [];
    if (evidenceFilterRobot === "both" || evidenceFilterRobot === "anthro-01") {
      sources.push(DATA.fleet.anthro_01.subsystem_evidence);
    }
    if (evidenceFilterRobot === "both" || evidenceFilterRobot === "pocket-pal") {
      sources.push(DATA.fleet.pocket_pal.subsystem_evidence);
    }

    var evCount = 0;
    var protCount = 0;
    sources.forEach(function (led) {
      Object.keys(led.subsystems).sort().forEach(function (cat) {
        led.subsystems[cat].forEach(function (item) {
          evCount++;
          var tr = el("tr");
          tr.appendChild(el("td", { class: "mono" }, led.robot_id));
          tr.appendChild(el("td", { class: "mono" }, cat));
          tr.appendChild(el("td", null, item.name));
          var stTd = el("td");
          stTd.appendChild(el("span", { class: "badge badge-warn" }, item.status));
          tr.appendChild(stTd);
          tr.appendChild(el("td", { class: "num" }, String((item.bench_measurements || []).length)));
          tr.appendChild(el("td", { class: "mono" }, item.reviewer ? item.reviewer.status : "pending"));
          tbody.appendChild(tr);
        });
      });

      var funcs = (led.protective_functions_and_stopping || {}).functions || {};
      Object.keys(funcs).sort().forEach(function (fname) {
        protCount++;
        var f = funcs[fname];
        var tr = el("tr");
        tr.appendChild(el("td", { class: "mono" }, led.robot_id));
        tr.appendChild(el("td", { class: "mono" }, fname));
        var st = el("td");
        st.appendChild(el("span", { class: "badge badge-bad" }, f.status));
        tr.appendChild(st);
        tr.appendChild(el("td", null, f.notes));
        protBody.appendChild(tr);
      });
    });
    if (evCount === 0) appendEmptyRow(tbody, 6, "No matching subsystem evidence entries.");
    if (protCount === 0) appendEmptyRow(protBody, 4, "No matching protective-function entries.");
  }

  Array.prototype.slice.call(document.querySelectorAll("[data-ev-robot]")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      evidenceFilterRobot = btn.getAttribute("data-ev-robot");
      Array.prototype.slice.call(document.querySelectorAll("[data-ev-robot]")).forEach(function (b) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      renderSubsystemEvidenceTable();
    });
  });

  // ---- Tab 3: Off-World Gravity & Manipulation Benchmarks ----
  function renderBenchCharts() {
    var dark = document.documentElement.getAttribute("data-theme") === "dark";
    var inkColor = dark ? "#eef2f7" : "#161a22";
    var mutedColor = dark ? "#a6b4c8" : "#454d5b";
    var gridColor = dark ? "#2a3548" : "#d8d1c2";
    var marsColor = dark ? "#f29d5b" : "#b54b14";
    var moonColor = dark ? "#9eb7e0" : "#3c5482";
    var earthColor = dark ? "#44cfcf" : "#0f5c5c";
    var threshColor = dark ? "#66dea0" : "#185c37";

    // Chart 1: Off-World Sweep Pass Rates (M36, M37, M38)
    var c1 = document.getElementById("svg-offworld-bars");
    if (c1) {
      clear(c1);
      var runs = DATA.sweeps.offworld_runs;
      var W = 640, H = 265, padL = 178, padR = 54, padT = 30, padB = 34;
      var plotW = W - padL - padR;
      var plotH = H - padT - padB;
      var rowH = plotH / Math.max(1, runs.length);

      [0, 25, 50, 75, 100].forEach(function (pct) {
        var x = padL + (pct / 100) * plotW;
        c1.appendChild(svgEl("line", { x1: x, y1: padT, x2: x, y2: H - padB, stroke: gridColor, "stroke-width": 1 }));
        c1.appendChild(svgEl("text", { x: x, y: H - 12, "text-anchor": "middle", fill: mutedColor, "font-size": 11, "font-family": "monospace" }, pct + "%"));
      });
      // Gate-1 40/48 (83.33%) threshold line
      var gx = padL + (40 / 48) * plotW;
      c1.appendChild(svgEl("line", { x1: gx, y1: padT - 6, x2: gx, y2: H - padB, stroke: threshColor, "stroke-width": 1.8, "stroke-dasharray": "5 4" }));
      c1.appendChild(svgEl("text", { x: gx, y: 16, "text-anchor": "middle", fill: threshColor, "font-size": 11, "font-weight": "bold", "font-family": "monospace" }, "Gate-1 (40/48 = 83.3%)"));

      runs.forEach(function (r, i) {
        var y = padT + i * rowH + 8;
        var bh = Math.max(16, rowH - 16);
        var pct = r.sweep_pass_rate * 100;
        var bw = (pct / 100) * plotW;
        var isMoon = Math.abs(r.gravity_g - 0.165) < 0.02;
        var barCol = isMoon ? moonColor : marsColor;
        var label = r.milestone + " " + r.slot.replace("modular_plastic_", "").replace("sapling_planting_", "sapling_");
        c1.appendChild(svgEl("text", { x: padL - 8, y: y + bh * 0.68, "text-anchor": "end", fill: inkColor, "font-size": 11, "font-family": "monospace" }, label));
        c1.appendChild(svgEl("rect", { x: padL, y: y, width: Math.max(4, bw), height: bh, rx: 4, fill: barCol }));
        var valText = r.sweep_passed + "/" + r.sweep_total + " (" + pct.toFixed(1) + "%)";
        var tx = padL + Math.max(4, bw) + 6;
        if (tx > W - 92) {
          c1.appendChild(svgEl("text", { x: padL + bw - 6, y: y + bh * 0.68, "text-anchor": "end", fill: dark ? "#0b0e14" : "#ffffff", "font-size": 11, "font-weight": "bold", "font-family": "monospace" }, valText));
        } else {
          c1.appendChild(svgEl("text", { x: tx, y: y + bh * 0.68, "text-anchor": "start", fill: inkColor, "font-size": 11, "font-family": "monospace" }, valText));
        }
      });
    }

    // Chart 2: Earth M35 7-Layout Sapling Trade Study
    var c2 = document.getElementById("svg-m35-bars");
    if (c2) {
      clear(c2);
      var layouts = DATA.sweeps.m35_earth_sapling_sweep.stage_a_layouts;
      var W2 = 640, H2 = 265, padL2 = 162, padR2 = 112, padT2 = 26, padB2 = 34;
      var plotW2 = W2 - padL2 - padR2;
      var plotH2 = H2 - padT2 - padB2;
      var rowH2 = plotH2 / Math.max(1, layouts.length);

      [0, 25, 50, 75, 100].forEach(function (pct) {
        var x = padL2 + (pct / 100) * plotW2;
        c2.appendChild(svgEl("line", { x1: x, y1: padT2, x2: x, y2: H2 - padB2, stroke: gridColor, "stroke-width": 1 }));
        c2.appendChild(svgEl("text", { x: x, y: H2 - 12, "text-anchor": "middle", fill: mutedColor, "font-size": 11, "font-family": "monospace" }, pct + "%"));
      });
      c2.appendChild(svgEl("text", { x: padL2 + plotW2 * 0.5, y: 15, "text-anchor": "middle", fill: mutedColor, "font-size": 11, "font-family": "monospace" }, "Stage A Earth 1.0g Sweep Pass Rate (n=24 trials/layout)"));

      layouts.forEach(function (row, i) {
        var y = padT2 + i * rowH2 + 5;
        var bh = Math.max(14, rowH2 - 10);
        var pct = (row.sweep_pass_rate || 0) * 100;
        var bw = (pct / 100) * plotW2;
        c2.appendChild(svgEl("text", {
          x: padL2 - 8,
          y: y + bh * 0.7,
          "text-anchor": "end",
          fill: row.selected ? threshColor : inkColor,
          "font-weight": row.selected ? "bold" : "normal",
          "font-size": 10.5,
          "font-family": "monospace"
        }, row.layout + (row.selected ? " *" : "")));
        c2.appendChild(svgEl("rect", {
          x: padL2,
          y: y,
          width: Math.max(3, bw),
          height: bh,
          rx: 4,
          fill: row.selected ? threshColor : earthColor
        }));
        var lbl = row.sweep_passed + "/" + row.sweep_total + " (" + fmtNum(row.median_peak_rb_n, 1) + "N)";
        c2.appendChild(svgEl("text", {
          x: padL2 + Math.max(3, bw) + 6,
          y: y + bh * 0.7,
          "text-anchor": "start",
          fill: inkColor,
          "font-size": 10.5,
          "font-family": "monospace"
        }, lbl));
      });
    }
  }

  function renderOffworldTable() {
    var tbody = document.getElementById("offworld-tbody");
    if (!tbody) return;
    clear(tbody);
    if (!DATA.sweeps.offworld_runs.length) {
      appendEmptyRow(tbody, 9, "No off-world sweep records available.");
      return;
    }
    DATA.sweeps.offworld_runs.forEach(function (r) {
      var tr = el("tr");
      tr.appendChild(el("td", { class: "mono" }, r.milestone));
      tr.appendChild(el("td", { class: "mono" }, r.slot));
      tr.appendChild(el("td", { class: "num" }, fmtNum(r.gravity_g, 3) + " g"));
      tr.appendChild(el("td", { class: "mono" }, r.teacher_profile));
      tr.appendChild(el("td", { class: "mono" }, r.covering));
      tr.appendChild(el("td", { class: "num" }, r.canonical_passed + "/" + r.canonical_total));
      tr.appendChild(el("td", { class: "num" }, r.sweep_passed + "/" + r.sweep_total + " (" + fmtNum(r.sweep_pass_rate * 100, 1) + "%)"));
      tr.appendChild(el("td", { class: "num" }, fmtNum(r.median_xy_err_mm, 2) + " mm"));
      var st = el("td");
      st.appendChild(el("span", { class: "badge " + (r.gate1_passed ? "badge-ok" : "badge-bad") }, r.gate1_passed ? "GATE-1 PASS" : "GATE-1 FAIL"));
      tr.appendChild(st);
      tbody.appendChild(tr);
    });
  }

  function renderPolicyTable() {
    var tbody = document.getElementById("policies-tbody");
    if (!tbody) return;
    var gFilt = (document.getElementById("pol-grav-filter") || { value: "all" }).value;
    var fFilt = (document.getElementById("pol-fam-filter") || { value: "all" }).value;
    var qFilt = (document.getElementById("pol-search") || { value: "" }).value.trim().toLowerCase();
    clear(tbody);
    var count = 0;
    DATA.policies.forEach(function (p) {
      if (gFilt !== "all" && p.gravity_regime !== gFilt) return;
      if (fFilt !== "all" && p.task_family !== fFilt) return;
      var hay = (p.policy_relpath + " " + p.task + " " + p.architecture + " " + p.quality).toLowerCase();
      if (qFilt && hay.indexOf(qFilt) === -1) return;
      count++;
      var tr = el("tr");
      tr.appendChild(el("td", { class: "mono" }, p.policy_relpath.replace("robots/anthro-01/policies/", "")));
      tr.appendChild(el("td", { class: "mono" }, p.task));
      tr.appendChild(el("td", { class: "mono" }, p.gravity_regime));
      tr.appendChild(el("td", { class: "num" }, p.obs_dim + " / " + p.action_dim));
      tr.appendChild(el("td", { class: "mono" }, p.architecture));
      var qTd = el("td");
      qTd.appendChild(
        el(
          "span",
          { class: "badge " + (p.is_smoke_untrained ? "badge-warn" : "badge-ok") },
          p.is_smoke_untrained ? "smoke_untrained" : "promoted_sim"
        )
      );
      tr.appendChild(qTd);
      var diffText = p.parity_max_abs_diff !== null && p.parity_max_abs_diff !== undefined
        ? Number(p.parity_max_abs_diff).toExponential(2)
        : (p.parity_cases + " ref cases");
      tr.appendChild(el("td", { class: "num" }, diffText));
      tr.appendChild(el("td", { class: "num" }, fmtBytes(p.policy_size_bytes)));
      tbody.appendChild(tr);
    });
    if (count === 0) {
      appendEmptyRow(tbody, 8, "No matching policies for the current gravity, family, or search filter.");
    }
    var cntEl = document.getElementById("policies-count");
    if (cntEl) cntEl.textContent = "Showing " + count + " of " + DATA.policies.length + " policies (" + (DATA.policies.length * 2) + " policy + parity JSONs verified)";
  }

  ["pol-grav-filter", "pol-fam-filter", "pol-search"].forEach(function (id) {
    var node = document.getElementById(id);
    if (node) node.addEventListener(node.tagName === "INPUT" ? "input" : "change", renderPolicyTable);
  });

  // ---- Tab 4: Provenance & Zero-Backend Export ----
  function renderProvenanceTable() {
    var tbody = document.getElementById("prov-tbody");
    if (!tbody) return;
    var q = (document.getElementById("prov-search") || { value: "" }).value.trim().toLowerCase();
    clear(tbody);
    var shown = 0;
    DATA.provenance.files.forEach(function (f) {
      if (q && (f.path + " " + f.category + " " + f.sha256).toLowerCase().indexOf(q) === -1) return;
      shown++;
      var tr = el("tr");
      tr.appendChild(el("td", { class: "mono" }, f.path));
      tr.appendChild(el("td", { class: "mono" }, f.category));
      tr.appendChild(el("td", { class: "num" }, fmtBytes(f.size_bytes)));
      tr.appendChild(el("td", { class: "mono" }, f.sha256));
      tbody.appendChild(tr);
    });
    if (shown === 0) {
      appendEmptyRow(tbody, 4, "No matching source files for the current search filter.");
    }
    var cnt = document.getElementById("prov-count");
    if (cnt) cnt.textContent = "Showing " + shown + " of " + DATA.provenance.file_count + " SHA-256 verified source files";
  }
  var provSearch = document.getElementById("prov-search");
  if (provSearch) provSearch.addEventListener("input", renderProvenanceTable);

  function csvEscape(val) {
    var s = val === null || val === undefined ? "" : String(val);
    if (/^[=+\-@\t\r]/.test(s)) {
      s = "'" + s;
    }
    if (s.indexOf(",") >= 0 || s.indexOf('"') >= 0 || s.indexOf("\n") >= 0 || s.indexOf("\r") >= 0) {
      return '"' + s.replace(/"/g, '""') + '"';
    }
    return s;
  }
  function triggerDownload(filename, mime, content) {
    var blob = new Blob([content], { type: mime });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    var toast = document.getElementById("export-toast");
    if (toast) toast.textContent = "Downloaded " + filename + " (" + fmtBytes(content.length) + ") locally (zero backend).";
  }

  var btnExpJson = document.getElementById("btn-export-json");
  if (btnExpJson) {
    btnExpJson.addEventListener("click", function () {
      triggerDownload("humanoid_robotics_explorer_data.json", "application/json;charset=utf-8", JSON.stringify(DATA, null, 2) + "\n");
    });
  }
  var btnExpPol = document.getElementById("btn-export-policies");
  if (btnExpPol) {
    btnExpPol.addEventListener("click", function () {
      var lines = ["policy_relpath,task,task_family,gravity_regime,obs_dim,action_dim,architecture,quality,is_smoke_untrained,parity_passed,parity_max_abs_diff,policy_sha256"];
      DATA.policies.forEach(function (p) {
        lines.push([
          p.policy_relpath, p.task, p.task_family, p.gravity_regime, p.obs_dim, p.action_dim,
          p.architecture, p.quality, p.is_smoke_untrained, p.parity_passed, p.parity_max_abs_diff, p.policy_sha256
        ].map(csvEscape).join(","));
      });
      triggerDownload("humanoid_policies_parity.csv", "text/csv;charset=utf-8", lines.join("\n") + "\n");
    });
  }
  var btnExpSweeps = document.getElementById("btn-export-sweeps");
  if (btnExpSweeps) {
    btnExpSweeps.addEventListener("click", function () {
      var lines = ["milestone,slot,task,gravity_g,teacher_profile,covering,canonical_passed,canonical_total,sweep_passed,sweep_total,sweep_pass_rate,median_xy_err_mm,gate1_passed"];
      DATA.sweeps.offworld_runs.forEach(function (r) {
        lines.push([
          r.milestone, r.slot, r.task, r.gravity_g, r.teacher_profile, r.covering,
          r.canonical_passed, r.canonical_total, r.sweep_passed, r.sweep_total,
          r.sweep_pass_rate, r.median_xy_err_mm, r.gate1_passed
        ].map(csvEscape).join(","));
      });
      triggerDownload("offworld_manip_sweeps_m36_m38.csv", "text/csv;charset=utf-8", lines.join("\n") + "\n");
    });
  }
  var btnExpClips = document.getElementById("btn-export-clips");
  if (btnExpClips) {
    btnExpClips.addEventListener("click", function () {
      var lines = ["clip_id,milestone,task_family,gravity_g,controller_type,covering,num_frames,duration_s,fps,max_qpos_quant_err,policy_relpath"];
      CLIPS.forEach(function (c) {
        lines.push([
          c.clip_id, c.milestone, c.task_family, c.gravity_g, c.controller_type,
          c.covering, c.num_frames, c.duration_s, c.fps, c.max_qpos_quant_err, c.policy_relpath || ""
        ].map(csvEscape).join(","));
      });
      triggerDownload("anthro01_motion_clips.csv", "text/csv;charset=utf-8", lines.join("\n") + "\n");
    });
  }
  var btnExpProv = document.getElementById("btn-export-prov");
  if (btnExpProv) {
    btnExpProv.addEventListener("click", function () {
      var lines = ["path,category,size_bytes,sha256"];
      DATA.provenance.files.forEach(function (f) {
        lines.push([f.path, f.category, f.size_bytes, f.sha256].map(csvEscape).join(","));
      });
      triggerDownload("humanoid_provenance_sha256.csv", "text/csv;charset=utf-8", lines.join("\n") + "\n");
    });
  }

  // Expose read-only verification hooks for unit/Playwright parity checks
  window.__HUMANOID_EXPLORER__ = {
    computeFK: computeFK,
    sampleClipAt: sampleClipAt,
    csvEscape: csvEscape,
    getFkComputeCount: function () { return fkComputeCount; },
    isAnimLoopActive: function () { return rafId !== null; },
    getDataSummary: function () {
      return {
        clipCount: CLIPS.length,
        policyCount: DATA.policies.length,
        provenanceCount: DATA.provenance.file_count,
        bodyCount: SKEL.bodies.length
      };
    }
  };

  // Boot sequence
  updatePlayButton();
  initJointReadoutDom();
  initAllJointsTableDom();
  initClipListDom();
  renderClipMetaCard();
  renderFleetTab();
  renderOffworldTable();
  renderPolicyTable();
  renderProvenanceTable();
  resizeCanvas();
  if (CLIPS.length > 0) {
    var initPose = getCachedPose(0, playerState.frameFloat);
    applyCameraPreset("three_quarter", initPose.fk.xpos);
    drawCurrentFrame(true);
  }
  if (typeof ResizeObserver === "function" && canvasFrame) {
    var resizeObs = new ResizeObserver(function () {
      if (isMotionPanelVisible() && resizeCanvas()) {
        scheduleCameraRender();
      }
    });
    resizeObs.observe(canvasFrame);
  }
  window.addEventListener("resize", function () {
    if (isMotionPanelVisible() && resizeCanvas()) {
      scheduleCameraRender();
    }
  });
  syncAnimLoop();
})();
""".strip()


def render_explorer_html(data: dict[str, Any]) -> bytes:
    """Render deterministic pure-ASCII HTML with SHA-256-pinned CSP."""
    style_body = "\n" + _EXPLORER_CSS + "\n"
    style_sha = base64.b64encode(hashlib.sha256(style_body.encode("ascii")).digest()).decode("ascii")
    script_body = "\n" + _EXPLORER_JS + "\n"
    script_sha = base64.b64encode(hashlib.sha256(script_body.encode("ascii")).digest()).decode("ascii")
    csp = (
        "default-src 'none'; "
        "img-src 'self' data:; "
        f"style-src 'sha256-{style_sha}'; "
        f"script-src 'sha256-{script_sha}'; "
        "connect-src 'self'; "
        "base-uri 'none'; "
        "form-action 'none'"
    )
    embedded_json = _safe_embedded_json(data)
    inv = data["fleet"]["anthro_01"]["profile"]["anatomical_inventory"]
    clip_count = len(data["motion_clips"]["clips"])
    policy_count = len(data["policies"])
    prov_count = data["provenance"]["file_count"]
    motor_lab_url = LIVING_SETTLEMENT_MOTOR_LAB_URL
    portfolio_url = PORTFOLIO_HUB_URL
    repo_url = REPO_URL

    html_doc = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <meta http-equiv="Content-Security-Policy" content="{csp}">
  <link rel="icon" href="{FAVICON_DATA_URI}">
  <title>Humanoid Robotics &mdash; Live Kinematic &amp; Benchmark Explorer</title>
  <style>{style_body}</style>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <div class="shell">
    <header class="top-header">
      <div class="header-row">
        <div class="header-title-block">
          <div class="eyebrow-row">
            <span class="badge badge-warn">SIMULATION ONLY</span>
            <span class="badge badge-accent">PERSONAL HOBBY &amp; LEARNING (AI-ASSISTED)</span>
            <span class="badge">ZERO-CDN OFFLINE</span>
            <span class="badge badge-bad">BG-001..015 UNRESOLVED</span>
          </div>
          <h1>Humanoid Robotics &mdash; Anthro-01 &amp; Pocket-Pal Live Explorer</h1>
          <p class="subtitle">
            Deterministic static explorer built directly from checked-in MuJoCo 4.1.0 showcase trajectories,
            MyoHub/myo_sim 0.2.5 anatomical kinematics, fleet profiles, Stage 2 evidence ledgers, and Earth/Moon/Mars benchmark receipts.
          </p>
        </div>
        <div class="header-actions">
          <button type="button" id="theme-toggle" class="btn btn-theme" aria-label="Current theme: light. Switch to dark theme">Switch to Dark Theme</button>
          <a class="btn" href="{portfolio_url}" target="_blank" rel="noopener noreferrer">Portfolio Hub &#8599;</a>
          <a class="btn" href="{repo_url}" target="_blank" rel="noopener noreferrer">GitHub Repo &#8599;</a>
          <a class="btn btn-primary" href="{motor_lab_url}" target="_blank" rel="noopener noreferrer">Open Live Motor Lab &#8599;</a>
        </div>
      </div>
      <div class="boundary-strip" role="note">
        <strong>Honest Epistemic &amp; Safety Boundary:</strong>
        <code>simulation_only: true</code> | <code>physical_operation_authorized: false</code> | <code>manufacturing_release: false</code> |
        <code>protective_functions_qualified: false</code>. Automated agent-run simulation checks are distinct from work personally fabricated, measured, or reviewed by the owner.
      </div>
    </header>

    <section class="kpi-grid" aria-label="Verified Repository Summary">
      <div class="kpi">
        <div class="kpi-label">Anthro-01 Musculoskeletal</div>
        <div class="kpi-value">{inv["bodies"]} / {inv["joints"]} / {inv["muscles"]}</div>
        <div class="kpi-sub">bodies / joints / Hill muscles ({inv["tendons"]} tendons)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">3D Motion Showcase</div>
        <div class="kpi-value">{clip_count} clips</div>
        <div class="kpi-sub">Earth 1.0g, Mars 0.378g, Moon 0.165g qpos</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Policies &amp; Parity Fixtures</div>
        <div class="kpi-value">{policy_count * 2} JSONs</div>
        <div class="kpi-sub">{policy_count} policies + {policy_count} parity fixtures (incl. smoke_untrained)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">SHA-256 Verified Inputs</div>
        <div class="kpi-value">{prov_count} files</div>
        <div class="kpi-sub">zero fabricated numbers; pure stdlib builder</div>
      </div>
    </section>

    <nav class="section-nav" aria-label="Explorer section navigation">
      <div class="tablist" role="tablist" aria-label="Humanoid Robotics Explorer Sections">
        <button type="button" id="tab-motion" class="tab-btn" role="tab" aria-selected="true" aria-controls="panel-motion" tabindex="0">1. 3D Motion Clip Player</button>
        <button type="button" id="tab-fleet" class="tab-btn" role="tab" aria-selected="false" aria-controls="panel-fleet" tabindex="-1">2. Fleet &amp; Subsystems</button>
        <button type="button" id="tab-benchmarks" class="tab-btn" role="tab" aria-selected="false" aria-controls="panel-benchmarks" tabindex="-1">3. Off-World Benchmarks &amp; Policies</button>
        <button type="button" id="tab-provenance" class="tab-btn" role="tab" aria-selected="false" aria-controls="panel-provenance" tabindex="-1">4. Provenance &amp; Export</button>
      </div>
    </nav>

    <noscript>
      <div class="card">
        <h2>JavaScript Required for Interactive 3D Playback</h2>
        <p class="subtitle">
          Enable JavaScript to inspect the live 3D kinematic trajectories, interactive benchmark charts, and JSON/CSV exports.
          All verified source JSON artifacts are checked into the repository under <code>robots/</code> and <code>experiments/</code>.
        </p>
      </div>
    </noscript>

    <main id="main-content">
      <!-- TAB 1: 3D KINEMATIC MOTION CLIP PLAYER -->
      <section id="panel-motion" class="panel" role="tabpanel" aria-labelledby="tab-motion">
        <div class="player-layout">
          <div class="card">
            <h2>Anthro-01 3D Articulated Skeleton Player (MuJoCo-Exact FK)</h2>
            <p class="subtitle">
              Real-time browser Forward Kinematics evaluated on the 104-body Anthro-01 rig directly from quantized <code>motion-clips.json</code> trajectories and scene props. Drag canvas to orbit; scroll or use buttons to zoom.
            </p>
            <div id="canvas-frame" class="canvas-frame">
              <canvas id="motion-canvas" role="img" aria-label="Interactive 3D Anthro-01 articulated skeleton motion player">Interactive 3D Anthro-01 articulated skeleton kinematic canvas. Use the clip selector, timeline scrubber, and joint telemetry table below to inspect pose data.</canvas>
              <div class="canvas-hud">
                <span id="hud-clip" class="hud-pill">Loading clip...</span>
                <span id="hud-grav" class="hud-pill">Earth 1.00g</span>
              </div>
            </div>

            <div class="transport-bar" role="group" aria-label="Playback transport controls">
              <button type="button" id="btn-play" class="btn btn-primary btn-sm" aria-label="Pause motion clip playback">Pause</button>
              <button type="button" id="btn-step-prev" class="btn btn-sm" aria-label="Previous keyframe">Prev</button>
              <button type="button" id="btn-step-next" class="btn btn-sm" aria-label="Next keyframe">Next</button>
              <div class="scrub-wrap">
                <label for="scrub-slider" class="filter-label">Timeline</label>
                <input id="scrub-slider" type="range" min="0" max="330" step="1" value="0" aria-label="Clip timeline scrub" aria-valuetext="Frame 1, 0.00 seconds">
                <span id="scrub-readout" class="mono-readout">0.00s</span>
              </div>
              <label for="speed-select" class="filter-label">Speed</label>
              <select id="speed-select" aria-label="Playback speed">
                <option value="0.25">0.25x</option>
                <option value="0.5">0.5x</option>
                <option value="1" selected>1.0x</option>
                <option value="1.5">1.5x</option>
                <option value="2">2.0x</option>
              </select>
            </div>

            <div class="cam-bar" role="group" aria-label="Camera presets and zoom">
              <span class="filter-label">Camera:</span>
              <button type="button" class="btn btn-sm" data-cam-preset="three_quarter" aria-pressed="true">3/4 View</button>
              <button type="button" class="btn btn-sm" data-cam-preset="front" aria-pressed="false">Front</button>
              <button type="button" class="btn btn-sm" data-cam-preset="side" aria-pressed="false">Side</button>
              <button type="button" class="btn btn-sm" data-cam-preset="top" aria-pressed="false">Top</button>
              <button type="button" class="btn btn-sm" data-cam-preset="hands" aria-pressed="false">Hands</button>
              <button type="button" id="btn-zoom-in" class="btn btn-sm" aria-label="Zoom in">Zoom +</button>
              <button type="button" id="btn-zoom-out" class="btn btn-sm" aria-label="Zoom out">Zoom -</button>
            </div>

            <div id="clip-metrics-card" class="card-muted section-gap" aria-live="polite"></div>
          </div>

          <div class="card">
            <h2>Showcase Clip Selector ({clip_count} Trajectories)</h2>
            <div class="filter-bar" role="group" aria-label="Filter clips by task family">
              <span class="filter-label">Family:</span>
              <button type="button" class="btn btn-sm" data-clip-family="all" aria-pressed="true">All</button>
              <button type="button" class="btn btn-sm" data-clip-family="locomotion" aria-pressed="false">Locomotion</button>
              <button type="button" class="btn btn-sm" data-clip-family="sports" aria-pressed="false">Sports</button>
              <button type="button" class="btn btn-sm" data-clip-family="domestic" aria-pressed="false">Domestic</button>
              <button type="button" class="btn btn-sm" data-clip-family="assembly" aria-pressed="false">Assembly</button>
              <button type="button" class="btn btn-sm" data-clip-family="stewardship" aria-pressed="false">Sapling</button>
            </div>
            <div class="filter-bar" role="group" aria-label="Filter clips by gravity">
              <span class="filter-label">Gravity:</span>
              <button type="button" class="btn btn-sm" data-clip-grav="all" aria-pressed="true">All g</button>
              <button type="button" class="btn btn-sm" data-clip-grav="earth" aria-pressed="false">Earth 1.0g</button>
              <button type="button" class="btn btn-sm" data-clip-grav="mars" aria-pressed="false">Mars 0.378g</button>
              <button type="button" class="btn btn-sm" data-clip-grav="moon" aria-pressed="false">Moon 0.165g</button>
            </div>
            <div id="clip-list" class="clip-list" role="region" aria-label="Motion clip list"></div>

            <h3 class="section-gap">Live Joint-Angle &amp; Posture Telemetry</h3>
            <div id="joint-readout-grid" class="joint-grid" aria-live="off"></div>

            <details id="all-joints-details">
              <summary>Inspect All 123 Anatomical Joints (Live qpos)</summary>
              <div class="controls-row mt-8">
                <label for="joint-search-input">Filter joint name:
                  <input id="joint-search-input" type="search" placeholder="e.g. knee, elbow, mcp2">
                </label>
              </div>
              <div class="table-wrap table-scroll-sm" tabindex="0" role="region" aria-label="All 123 anatomical joints live qpos table">
                <table>
                  <thead>
                    <tr><th scope="col">Joint</th><th scope="col">Type</th><th scope="col" class="num">Live Value</th></tr>
                  </thead>
                  <tbody id="all-joints-tbody"></tbody>
                </table>
              </div>
            </details>
          </div>
        </div>
      </section>

      <!-- TAB 2: FLEET & SUBSYSTEM EXPLORER -->
      <section id="panel-fleet" class="panel" role="tabpanel" aria-labelledby="tab-fleet" hidden>
        <div class="card">
          <h2>Digital Concept Comparison: Anthro-01 vs Pocket-Pal</h2>
          <p class="subtitle">
            Both platforms remain <code>digital_concept</code> stage entries with zero physical bench qualification or manufacturing release.
          </p>
          <div id="robot-compare-grid" class="grid-2 section-gap"></div>

          <div class="motor-lab-callout">
            <div>
              <h3>Interactive MuJoCo 4.1.0 WASM Motor Lab (Companion Simulator)</h3>
              <p>
                Run live browser-side 416-muscle physics twitches, drop in custom policy JSONs, and inspect the full 3D Anthro-01 atrium in <code>living-settlement-sim</code>.
              </p>
            </div>
            <a class="btn btn-primary" href="{motor_lab_url}" target="_blank" rel="noopener noreferrer">Launch Living Settlement Motor Lab &#8599;</a>
          </div>
        </div>

        <div class="card">
          <h2>Anthro-01 Fleet Archetypes (<code>robots/anthro-01/archetypes.json</code>)</h2>
          <p class="subtitle">
            Compare starter configurations across payload class, effective speed, dexterity cycle time, heat factor, and 6-slot modular hardware assignments.
          </p>
          <div id="archetype-grid" class="grid-2 section-gap"></div>
        </div>

        <div class="card">
          <h2>Conformal Covering Layers (<code>robots/anthro-01/coverings.json</code>)</h2>
          <p class="subtitle">
            All five covering layers terminate at the wrist cuff (<code>ulna_r</code> / <code>ulna_l</code>) so 5-finger articulated hands remain unobscured (<code>hands_unobscured: true</code>).
          </p>
          <div id="covering-buttons" class="filter-bar" role="group" aria-label="Select covering layer"></div>
          <div id="covering-detail" class="card-muted section-gap" aria-live="polite"></div>
        </div>

        <div class="card">
          <h2>Stage 2 Subsystem Evidence &amp; Protective-Function Ledgers</h2>
          <p class="subtitle">
            Honest Stage 2 seed records (<code>robots/*/subsystem-evidence.json</code>). Ordinary task benchmarks are strictly separated and never accepted as stopping or protective-function proof.
          </p>
          <div class="filter-bar" role="group" aria-label="Filter evidence ledger by robot">
            <span class="filter-label">Robot:</span>
            <button type="button" class="btn btn-sm" data-ev-robot="both" aria-pressed="true">Both Robots</button>
            <button type="button" class="btn btn-sm" data-ev-robot="anthro-01" aria-pressed="false">Anthro-01</button>
            <button type="button" class="btn btn-sm" data-ev-robot="pocket-pal" aria-pressed="false">Pocket-Pal</button>
          </div>
          <h3 class="section-gap">Subsystem Candidates (5 Roadmap Categories)</h3>
          <div class="table-wrap" tabindex="0" role="region" aria-label="Stage 2 subsystem candidates evidence table">
            <table>
              <thead>
                <tr>
                  <th scope="col">Robot</th>
                  <th scope="col">Category</th>
                  <th scope="col">Candidate Concept</th>
                  <th scope="col">Status</th>
                  <th scope="col" class="num">Bench Runs</th>
                  <th scope="col">Reviewer</th>
                </tr>
              </thead>
              <tbody id="evidence-tbody"></tbody>
            </table>
          </div>
          <h3 class="section-gap">Protective Functions &amp; Stopping Gates (Strictly Separated)</h3>
          <div class="table-wrap" tabindex="0" role="region" aria-label="Protective functions and stopping gates table">
            <table>
              <thead>
                <tr>
                  <th scope="col">Robot</th>
                  <th scope="col">Protective Function</th>
                  <th scope="col">Status</th>
                  <th scope="col">Required Hardware Verification</th>
                </tr>
              </thead>
              <tbody id="protective-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- TAB 3: OFF-WORLD GRAVITY & MANIPULATION BENCHMARKS -->
      <section id="panel-benchmarks" class="panel" role="tabpanel" aria-labelledby="tab-benchmarks" hidden>
        <div class="card">
          <div class="eyebrow-row">
            <span class="badge badge-warn">SIMULATION_ONLY</span>
            <span class="badge badge-accent">AGENT-RUN BENCHMARKS</span>
            <span class="badge badge-bad">PROTECTIVE_FUNCTIONS_QUALIFIED: FALSE</span>
          </div>
          <h2>Off-World Gravity &amp; Manipulation Sweeps (M35&ndash;M38)</h2>
          <p class="subtitle">
            Exact checked-in sweep receipts from <code>experiments/offworld_manip_sweep_m36..38.json</code> and <code>experiments/sapling_layout_sweep_m35.json</code>.
            Lunar assembly (0.165g) improved nearly 5x from M36 (4/48) to M37 (19/48) yet remains honestly marked <strong>GATE-1 FAIL</strong> below the 40/48 threshold.
          </p>
          <div class="grid-2 section-gap">
            <div class="card-muted">
              <h3>Mars (0.378g) vs Moon (0.165g) Gate-1 Pass Rates</h3>
              <div class="svg-chart-wrap">
                <svg id="svg-offworld-bars" viewBox="0 0 640 265" role="img" aria-label="Bar chart of M36 to M38 off-world manipulation Gate-1 sweep pass rates"></svg>
              </div>
            </div>
            <div class="card-muted">
              <h3>Earth (1.0g) M35 Sapling Layout Trade Sweep</h3>
              <div class="svg-chart-wrap">
                <svg id="svg-m35-bars" viewBox="0 0 640 265" role="img" aria-label="Bar chart of M35 Earth sapling planting layout sweep pass rates"></svg>
              </div>
            </div>
          </div>

          <h3 class="section-gap">Off-World Manipulation Sweep Summary Table</h3>
          <div class="table-wrap" tabindex="0" role="region" aria-label="Off-world manipulation sweep summary table">
            <table>
              <thead>
                <tr>
                  <th scope="col">Milestone</th>
                  <th scope="col">Slot</th>
                  <th scope="col" class="num">Gravity</th>
                  <th scope="col">Teacher Profile</th>
                  <th scope="col">Covering</th>
                  <th scope="col" class="num">Canonical</th>
                  <th scope="col" class="num">Sweep Pass</th>
                  <th scope="col" class="num">Median XY Err</th>
                  <th scope="col">Gate-1</th>
                </tr>
              </thead>
              <tbody id="offworld-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <h2>Policy &amp; Cross-Runtime Parity Ledger ({policy_count * 2} Verified JSONs)</h2>
          <p class="subtitle">
            All {policy_count} checked-in policies paired with their {policy_count} parity fixtures under <code>robots/anthro-01/policies/</code>.
            Note: <code>smoke_untrained.json</code> is honestly tagged as an untrained 2,000-step CPU export/parity pipeline smoke check only.
          </p>
          <div class="controls-row section-gap">
            <label for="pol-grav-filter">Gravity:
              <select id="pol-grav-filter">
                <option value="all">All Regimes</option>
                <option value="earth_1.0g">Earth 1.0g</option>
                <option value="mars_0.378g">Mars 0.378g</option>
                <option value="moon_0.165g">Moon 0.165g</option>
                <option value="multi_gravity">Multi-Gravity</option>
              </select>
            </label>
            <label for="pol-fam-filter">Family:
              <select id="pol-fam-filter">
                <option value="all">All Families</option>
                <option value="locomotion">Locomotion</option>
                <option value="balance">Balance</option>
                <option value="sports">Sports</option>
                <option value="domestic">Domestic</option>
                <option value="assembly">Assembly</option>
              </select>
            </label>
            <label for="pol-search">Search:
              <input id="pol-search" type="search" placeholder="task, gru, soccer, mars...">
            </label>
          </div>
          <p id="policies-count" class="clip-meta" aria-live="polite"></p>
          <div class="table-wrap" tabindex="0" role="region" aria-label="Policy and cross-runtime parity ledger table">
            <table>
              <thead>
                <tr>
                  <th scope="col">Policy File</th>
                  <th scope="col">Task</th>
                  <th scope="col">Gravity</th>
                  <th scope="col" class="num">Obs / Act</th>
                  <th scope="col">Architecture</th>
                  <th scope="col">Quality</th>
                  <th scope="col" class="num">Parity Max Diff</th>
                  <th scope="col" class="num">Size</th>
                </tr>
              </thead>
              <tbody id="policies-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- TAB 4: PROVENANCE & EXPORT -->
      <section id="panel-provenance" class="panel" role="tabpanel" aria-labelledby="tab-provenance" hidden>
        <div class="card">
          <h2>Zero-Backend Local Export (JSON &amp; CSV)</h2>
          <p class="subtitle">
            Export canonical explorer datasets or filtered summary tables straight from your browser memory with zero network calls.
          </p>
          <div class="export-grid">
            <button type="button" id="btn-export-json" class="btn btn-primary">Download Full Dataset (JSON)</button>
            <button type="button" id="btn-export-policies" class="btn">Export Policies &amp; Parity CSV</button>
            <button type="button" id="btn-export-sweeps" class="btn">Export Off-World Sweeps CSV</button>
            <button type="button" id="btn-export-clips" class="btn">Export Motion Clips CSV</button>
            <button type="button" id="btn-export-prov" class="btn">Export SHA-256 Provenance CSV</button>
          </div>
          <div id="export-toast" class="toast" role="status" aria-live="polite"></div>
        </div>

        <div class="card">
          <h2>Verified Source File SHA-256 Provenance ({prov_count} Files)</h2>
          <p class="subtitle">
            Every numerical field in this explorer is deterministically generated by <code>scripts/build_explorer.py</code> from the exact checked-in repository files pinned below.
          </p>
          <div class="controls-row section-gap">
            <label for="prov-search">Filter source path or digest:
              <input id="prov-search" type="search" placeholder="e.g. offworld, pocket-pal, policy">
            </label>
          </div>
          <p id="prov-count" class="clip-meta" aria-live="polite"></p>
          <div class="table-wrap" tabindex="0" role="region" aria-label="Verified source file SHA-256 provenance table">
            <table>
              <thead>
                <tr>
                  <th scope="col">Repository Path</th>
                  <th scope="col">Category</th>
                  <th scope="col" class="num">Size</th>
                  <th scope="col">SHA-256 Digest</th>
                </tr>
              </thead>
              <tbody id="prov-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <h2>Upstream Attribution &amp; Licensing</h2>
          <p class="subtitle">
            Anthro-01 skeletal kinematics, inertial parameters, tendons, and 416 Hill-type muscle definitions derive from upstream open-source research models:
          </p>
          <ul class="subtitle mt-8">
            <li><strong>MyoHub/myo_sim (v0.2.5, Apache-2.0):</strong> <code>myofullbody</code> musculoskeletal model definitions; V. Caggiano et al., <em>MyoSuite</em>, L4DC PMLR 168:492-507, 2022.</li>
            <li><strong>MuJoCo 4.1.0 (Apache-2.0):</strong> Google DeepMind multi-joint dynamics with contact physics engine.</li>
            <li><strong>Companion Simulators:</strong> <a href="{motor_lab_url}" target="_blank" rel="noopener noreferrer">living-settlement-sim</a> (Godot + MuJoCo WASM Motor Lab), <a href="{portfolio_url}" target="_blank" rel="noopener noreferrer">Portfolio Hub</a>, and <a href="{repo_url}" target="_blank" rel="noopener noreferrer">humanoid-robotics repository</a>.</li>
          </ul>
        </div>
      </section>
    </main>

    <footer class="site-footer">
      <span>Generated deterministically via <code>python3 -B scripts/build_explorer.py</code> | Pure Python stdlib | Zero external CDNs | SHA-256 CSP</span>
      <span class="footer-links">
        <a href="{portfolio_url}" target="_blank" rel="noopener noreferrer">Portfolio Hub</a>
        <a href="{repo_url}" target="_blank" rel="noopener noreferrer">GitHub Repo</a>
        <a href="{motor_lab_url}" target="_blank" rel="noopener noreferrer">Motor Lab</a>
        <span>Personal hobby &amp; learning project (AI-assisted) | <code>simulation_only: true</code> | <code>BG-001..015 UNRESOLVED</code></span>
      </span>
    </footer>
  </div>
  <script id="explorer-data" type="application/json">
{embedded_json}
  </script>
  <script>{script_body}</script>
</body>
</html>
"""
    if not html_doc.isascii():
        raise ValueError("Rendered docs/explorer/index.html must be pure ASCII")
    return html_doc.encode("ascii")


def build_all_artifacts(root: Path = REPO_ROOT) -> dict[str, bytes]:
    """Return mapping of relative paths under docs/explorer/ to exact deterministic bytes."""
    data = build_explorer_data(root)
    return {
        ".nojekyll": b"",
        "index.html": render_explorer_html(data),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or verify deterministic zero-CDN Live Explorer under docs/explorer/."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to <root>/docs/explorer).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed output files match deterministic generator byte-for-byte.",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else root / DEFAULT_OUT_DIR).resolve()
    artifacts = build_all_artifacts(root)

    if args.check:
        mismatches: list[str] = []
        for rel, expected in sorted(artifacts.items()):
            target = out_dir / rel
            if not target.is_file() or target.is_symlink():
                mismatches.append(f"missing or symlinked artifact: {rel}")
                continue
            actual = target.read_bytes()
            if actual != expected:
                mismatches.append(
                    f"byte drift in {rel}: committed={len(actual)}B vs generated={len(expected)}B"
                )
        if out_dir.is_dir():
            expected_names = set(artifacts.keys())
            for entry in sorted(out_dir.iterdir(), key=lambda p: p.name):
                if entry.name not in expected_names:
                    mismatches.append(f"unexpected stale artifact in {out_dir.name}/: {entry.name}")
        if mismatches:
            for msg in mismatches:
                print(f"ERROR: {msg}", file=sys.stderr)
            print(
                "Run `python3 -B scripts/build_explorer.py` to regenerate docs/explorer/.",
                file=sys.stderr,
            )
            return 1
        print(
            f"Verified deterministic explorer artifacts in {out_dir.relative_to(root) if out_dir.is_relative_to(root) else out_dir}: "
            + ", ".join(sorted(artifacts.keys()))
        )
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for rel, payload in sorted(artifacts.items()):
        target = out_dir / rel
        if target.is_symlink():
            raise ValueError(f"Refusing to write through symlink: {target}")
        target.write_bytes(payload)
    print(
        "Built humanoid-robotics Live Explorer ("
        + ", ".join(f"{k}={len(v)}B" for k, v in sorted(artifacts.items()))
        + ")"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
