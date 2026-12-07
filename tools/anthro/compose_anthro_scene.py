#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Procedural MuJoCo 4.1.0 MjSpec scene composer for Anthro-01.

Layers the 86 body-local visual bone meshes (LOD0/LOD1/LOD2), all 5 visual
covering modes from ``robots/anthro-01/coverings.json`` (``none``,
``legacy_printed_shell``, ``printed_polymer``, ``printed_metal``, and
``bioprinted_skin`` stopping at wrist cuffs with ``hands_unobscured: true``
plus Anagen hair and iris visual details), a grounded ``stand_neutral``
``<keyframe>``, clamped upstream ``myoarm`` tendon alpha (``<= 1.0``),
optional calibrated ``workbench_table``, ``calibration_vial`` grasp prop,
waist-height ``calibration_tote``, standing pelvis weld, and turntable options
on top of canonical ``robots/anthro-01/model/anthro01_physics.xml`` without
mutating canonical model files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PHYSICS_XML = REPO_ROOT / "robots" / "anthro-01" / "model" / "anthro01_physics.xml"
DEFAULT_RIG_MANIFEST = REPO_ROOT / "robots" / "anthro-01" / "model" / "rig-manifest.json"
DEFAULT_COVERINGS_JSON = REPO_ROOT / "robots" / "anthro-01" / "coverings.json"
DEFAULT_TOTE_XML = (
    REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_tote" / "model.xml"
)
DEFAULT_WORKBENCH_XML = (
    REPO_ROOT / "robots" / "anthro-01" / "assets" / "workbench_table" / "model.xml"
)
DEFAULT_PROP_XML = (
    REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_vial" / "model.xml"
)

WORKBENCH_SURFACE_Z = 0.800
DEFAULT_WORKBENCH_POS: tuple[float, float, float] = (-0.025, -0.52, 0.0)
# Rotate workbench +90 deg around +Z so table +X front faces +Y toward Anthro-01.
DEFAULT_WORKBENCH_QUAT: tuple[float, float, float, float] = (0.70710678, 0.0, 0.0, 0.70710678)
DEFAULT_FLOOR_TOTE_POS: tuple[float, float, float] = (0.0, -0.48, 0.0)
DEFAULT_FLOOR_PROP_POS: tuple[float, float, float] = (0.24, -0.44, 0.0)

COVERING_MODES: tuple[str, ...] = (
    "none",
    "legacy_printed_shell",
    "printed_polymer",
    "printed_metal",
    "bioprinted_skin",
)
VALID_LODS: tuple[str, ...] = ("lod0", "lod1", "lod2")

HAIR_PIGMENT_RGBA: dict[str, list[float]] = {
    "obsidian_black": [0.07, 0.07, 0.09, 1.0],
    "chestnut_brown": [0.28, 0.17, 0.11, 1.0],
    "auburn_copper": [0.46, 0.20, 0.12, 1.0],
    "golden_blonde": [0.76, 0.62, 0.34, 1.0],
    "silver_platinum": [0.79, 0.81, 0.84, 1.0],
}
HAIR_PIGMENTS: tuple[str, ...] = tuple(HAIR_PIGMENT_RGBA.keys())

IRIS_PIGMENT_RGBA: dict[str, list[float]] = {
    "cyan_sensor": [0.12, 0.78, 0.90, 1.0],
    "amber_hazel": [0.72, 0.50, 0.16, 1.0],
    "emerald_green": [0.16, 0.64, 0.36, 1.0],
    "sapphire_blue": [0.16, 0.42, 0.82, 1.0],
    "warm_brown": [0.38, 0.22, 0.12, 1.0],
}
IRIS_PIGMENTS: tuple[str, ...] = tuple(IRIS_PIGMENT_RGBA.keys())

FORBIDDEN_PATH_RE = re.compile(
    "|".join(
        (
            "/work" + "space/",
            "/ho" + "me/",
            "/Us" + "ers/",
            r"[A-Za-z]:\\",
        )
    )
)

MATERIAL_STYLE: dict[str, dict[str, Any]] = {
    "titanium": {
        "name": "anthro_titanium",
        "rgba": [0.74, 0.77, 0.81, 1.0],
        "metallic": 0.85,
        "roughness": 0.28,
        "specular": 0.70,
    },
    "carbon": {
        "name": "anthro_carbon",
        "rgba": [0.17, 0.18, 0.21, 1.0],
        "metallic": 0.10,
        "roughness": 0.45,
        "specular": 0.35,
    },
    "skull_sensor": {
        "name": "anthro_skull_sensor",
        "rgba": [0.86, 0.88, 0.91, 1.0],
        "metallic": 0.15,
        "roughness": 0.32,
        "specular": 0.50,
    },
}

POLYMER_SHELL_RGBA: list[float] = [0.84, 0.87, 0.91, 0.52]
POLYMER_TRIM_RGBA: list[float] = [0.22, 0.38, 0.56, 0.90]

# Visual-only material profiles for each non-"none" covering in coverings.json.
COVERING_STYLE: dict[str, dict[str, Any]] = {
    "legacy_printed_shell": {
        "shell_mat": "anthro_legacy_shell",
        "shell_rgba": [0.73, 0.71, 0.67, 0.62],
        "shell_metallic": 0.02,
        "shell_roughness": 0.62,
        "shell_specular": 0.28,
        "trim_mat": "anthro_legacy_trim",
        "trim_rgba": [0.30, 0.32, 0.35, 0.92],
        "trim_metallic": 0.08,
        "trim_roughness": 0.55,
        "trim_specular": 0.32,
        "shell_suffix": "_legacy_shell",
        "collar_suffix": "_legacy_collar",
        "pad_scale": 0.88,
        "include_neck": False,
    },
    "printed_polymer": {
        "shell_mat": "anthro_polymer_shell",
        "shell_rgba": list(POLYMER_SHELL_RGBA),
        "shell_metallic": 0.05,
        "shell_roughness": 0.40,
        "shell_specular": 0.40,
        "trim_mat": "anthro_polymer_trim",
        "trim_rgba": list(POLYMER_TRIM_RGBA),
        "trim_metallic": 0.05,
        "trim_roughness": 0.42,
        "trim_specular": 0.40,
        "shell_suffix": "_polymer_shell",
        "collar_suffix": "_polymer_collar",
        "pad_scale": 1.00,
        "include_neck": False,
    },
    "printed_metal": {
        "shell_mat": "anthro_metal_shell",
        "shell_rgba": [0.56, 0.60, 0.66, 0.76],
        "shell_metallic": 0.82,
        "shell_roughness": 0.26,
        "shell_specular": 0.78,
        "trim_mat": "anthro_metal_trim",
        "trim_rgba": [0.24, 0.27, 0.31, 0.96],
        "trim_metallic": 0.72,
        "trim_roughness": 0.30,
        "trim_specular": 0.72,
        "shell_suffix": "_metal_shell",
        "collar_suffix": "_metal_collar",
        "pad_scale": 1.16,
        "include_neck": True,
    },
    "bioprinted_skin": {
        "shell_mat": "anthro_bioprinted_skin",
        "shell_rgba": [0.85, 0.72, 0.63, 0.70],
        "shell_metallic": 0.0,
        "shell_roughness": 0.54,
        "shell_specular": 0.24,
        "trim_mat": "anthro_skin_wrist_cuff",
        "trim_rgba": [0.26, 0.36, 0.44, 0.94],
        "trim_metallic": 0.20,
        "trim_roughness": 0.38,
        "trim_specular": 0.45,
        "shell_suffix": "_skin_shell",
        "collar_suffix": "_skin_cuff",
        "pad_scale": 0.92,
        "include_neck": True,
    },
}

# Fairing bodies stopping at wrist cuffs (ulna_r, ulna_l) so bilateral 5-finger
# articulated hands remain completely unobscured (hands_unobscured: true).
# Tuple fields: (body_name, geom_shape, extra_radius_m)
POLYMER_FAIRING_BODIES: tuple[tuple[str, str, float], ...] = (
    ("torso", "ellipsoid", 0.012),
    ("pelvis", "ellipsoid", 0.010),
    ("head", "ellipsoid", 0.008),
    ("humerus_r", "capsule", 0.018),
    ("humerus_l", "capsule", 0.018),
    ("ulna_r", "capsule", 0.014),
    ("ulna_l", "capsule", 0.014),
    ("femur_r", "capsule", 0.024),
    ("femur_l", "capsule", 0.024),
    ("tibia_r", "capsule", 0.020),
    ("tibia_l", "capsule", 0.020),
)

WRIST_CUFF_STOP_BODIES: frozenset[str] = frozenset({"ulna_r", "ulna_l"})

# Subcutaneous vascular regions strictly inside the dermal envelope (matching
# coverings.json vascular_interface.vessel_regions: thoracic, neck_carotid,
# brachial, radial, femoral, tibial).
VASCULAR_VESSEL_BODIES: tuple[tuple[str, str, float], ...] = (
    ("torso", "thoracic", 0.0032),
    ("neck", "neck_carotid", 0.0022),
    ("humerus_r", "brachial_r", 0.0024),
    ("humerus_l", "brachial_l", 0.0024),
    ("ulna_r", "radial_r", 0.0020),
    ("ulna_l", "radial_l", 0.0020),
    ("femur_r", "femoral_r", 0.0030),
    ("femur_l", "femoral_l", 0.0030),
    ("tibia_r", "tibial_r", 0.0024),
    ("tibia_l", "tibial_l", 0.0024),
)


def _load_rig_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "humanoid-robotics/anthro-rig/1":
        raise ValueError(f"Unexpected rig-manifest schema: {data.get('schema')!r}")
    return data


def _load_coverings_spec(path: Path = DEFAULT_COVERINGS_JSON) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "humanoid-robotics/covering-specs/1":
        raise ValueError(f"Unexpected covering-specs schema: {data.get('schema')!r}")
    return data


def _build_standing_qpos_from_manifest(
    rig_manifest: dict[str, Any],
) -> np.ndarray:
    nq = int(rig_manifest["model_summary"]["nq"])
    qpos = np.zeros(nq, dtype=np.float64)
    joint_by_name = {j["name"]: j for j in rig_manifest["joints"]}

    for joint in rig_manifest["joints"]:
        adr = int(joint["qposadr"])
        q0 = joint.get("qpos0", 0.0)
        if joint["type"] == "free":
            qpos[adr : adr + 7] = [float(x) for x in q0]
        else:
            qpos[adr] = float(q0)

    standing = rig_manifest["standing_posture"]
    qpos[2] = float(standing["root_z"])
    for jname, val in standing["joints"].items():
        if jname in joint_by_name:
            qpos[int(joint_by_name[jname]["qposadr"])] = float(val)

    for eq in rig_manifest["equality_couplings"]:
        if not eq.get("active", True):
            continue
        c0, c1, c2, c3, c4 = (float(c) for c in eq["polycoef"])
        driven_adr = int(eq["driven_qposadr"])
        y0 = float(eq["driven_qpos0"])
        if eq["driver_qposadr"] is None:
            computed_y = y0 + c0
        else:
            dx = float(qpos[int(eq["driver_qposadr"])]) - float(eq["driver_qpos0"])
            computed_y = y0 + c0 + dx * (c1 + dx * (c2 + dx * (c3 + dx * c4)))
        qpos[driven_adr] = computed_y

    return qpos


def _clamp_tendon_rgba(spec: mujoco.MjSpec, physics_xml_path: Path) -> None:
    """Clamp upstream myoarm tendon rgba channels (e.g. alpha=41.0 -> 1.0) in-memory."""
    # Clamp default classes declared in the canonical XML without touching disk.
    xml_root = ET.fromstring(physics_xml_path.read_text(encoding="utf-8"))
    default_classes: set[str] = {"main"}
    for el in xml_root.iter("default"):
        cname = el.get("class")
        if cname:
            default_classes.add(cname)

    for cname in sorted(default_classes):
        dflt = spec.find_default(cname)
        if dflt is None:
            continue
        rgba = [float(c) for c in dflt.tendon.rgba]
        if any(c > 1.0 or c < 0.0 for c in rgba):
            dflt.tendon.rgba = [min(1.0, max(0.0, c)) for c in rgba]

    for tendon in spec.tendons:
        rgba = [float(c) for c in tendon.rgba]
        if any(c > 1.0 or c < 0.0 for c in rgba):
            tendon.rgba = [min(1.0, max(0.0, c)) for c in rgba]


def _add_visual_bone_meshes(
    spec: mujoco.MjSpec,
    rig_manifest: dict[str, Any],
    lod: str,
    model_dir: Path,
) -> None:
    mat_by_class: dict[str, str] = {}
    for cls_name, style in MATERIAL_STYLE.items():
        mat_name = str(style["name"])
        mat = spec.add_material(
            name=mat_name,
            rgba=list(style["rgba"]),
            metallic=float(style["metallic"]),
            roughness=float(style["roughness"]),
            specular=float(style["specular"]),
        )
        mat_by_class[cls_name] = mat.name

    for body_meta in rig_manifest["bodies"]:
        mesh_refs = body_meta.get("mesh_refs") or []
        if not mesh_refs:
            continue
        bname = str(body_meta["name"])
        body_el = spec.body(bname)
        if body_el is None:
            raise KeyError(f"Body {bname!r} from rig-manifest not found in physics XML")

        ref = mesh_refs[0]
        mesh_rel = str(ref[lod])
        mesh_file = (model_dir / mesh_rel).resolve()
        if not mesh_file.is_file():
            raise FileNotFoundError(f"Missing visual bone mesh: {mesh_file}")

        mname = f"anthro_vis_{bname}_{lod}"
        spec.add_mesh(
            name=mname,
            file=str(mesh_file),
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )

        mat_cls = str(body_meta.get("material_class", "titanium"))
        style = MATERIAL_STYLE[mat_cls]
        body_el.add_geom(
            name=f"{bname}_visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mname,
            material=mat_by_class[mat_cls],
            rgba=list(style["rgba"]),
            pos=[float(x) for x in ref.get("pos", [0.0, 0.0, 0.0])],
            quat=[float(x) for x in ref.get("quat", [1.0, 0.0, 0.0, 0.0])],
            group=2,
            contype=0,
            conaffinity=0,
            density=0.0,
            mass=0.0,
        )


def _add_bioprinted_skin_details(
    spec: mujoco.MjSpec,
    rig_manifest: dict[str, Any],
    *,
    hair_pigment: str,
    iris_pigment: str,
) -> None:
    """Add visual-only Anagen hair, bilateral iris details, and dermal vessels."""
    hair_rgba = list(HAIR_PIGMENT_RGBA[hair_pigment])
    iris_rgba = list(IRIS_PIGMENT_RGBA[iris_pigment])
    sclera_rgba = [0.94, 0.95, 0.96, 1.0]
    pupil_rgba = [0.04, 0.05, 0.06, 1.0]
    arterial_rgba = [0.76, 0.14, 0.16, 0.72]
    venous_rgba = [0.16, 0.34, 0.74, 0.72]

    hair_mat = spec.add_material(
        name="anthro_anagen_hair",
        rgba=hair_rgba,
        metallic=0.04,
        roughness=0.58,
        specular=0.25,
    )
    sclera_mat = spec.add_material(
        name="anthro_eye_sclera",
        rgba=sclera_rgba,
        metallic=0.0,
        roughness=0.18,
        specular=0.70,
    )
    iris_mat = spec.add_material(
        name="anthro_eye_iris",
        rgba=iris_rgba,
        metallic=0.12,
        roughness=0.16,
        specular=0.80,
    )
    pupil_mat = spec.add_material(
        name="anthro_eye_pupil",
        rgba=pupil_rgba,
        metallic=0.0,
        roughness=0.10,
        specular=0.85,
    )
    art_mat = spec.add_material(
        name="anthro_vessel_arterial",
        rgba=arterial_rgba,
        metallic=0.0,
        roughness=0.45,
        specular=0.30,
    )
    ven_mat = spec.add_material(
        name="anthro_vessel_venous",
        rgba=venous_rgba,
        metallic=0.0,
        roughness=0.45,
        specular=0.30,
    )

    body_meta_map = {str(b["name"]): b for b in rig_manifest["bodies"]}

    # Head local frame: +X = face forward (world -Y), +Y = scalp up (world +Z),
    # +Z = right side (world -X), -Z = left side (world +X).
    head_el = spec.body("head")
    if head_el is not None:
        # Anagen scalp cap & rear occipital hair volume
        head_el.add_geom(
            name="head_anagen_hair_crown",
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[-0.014, 0.098, 0.0],
            size=[0.090, 0.072, 0.082],
            material=hair_mat.name,
            rgba=hair_rgba,
            group=2,
            contype=0,
            conaffinity=0,
            density=0.0,
            mass=0.0,
        )
        head_el.add_geom(
            name="head_anagen_hair_back",
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[-0.044, 0.056, 0.0],
            size=[0.066, 0.076, 0.076],
            material=hair_mat.name,
            rgba=hair_rgba,
            group=2,
            contype=0,
            conaffinity=0,
            density=0.0,
            mass=0.0,
        )

        # Bilateral eyes: sclera, reversible iris pigment ring, and pupil
        for side, z_sign in (("r", 1.0), ("l", -1.0)):
            z_eye = 0.030 * z_sign
            head_el.add_geom(
                name=f"head_sclera_{side}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[0.077, 0.058, z_eye],
                size=[0.0102],
                material=sclera_mat.name,
                rgba=sclera_rgba,
                group=2,
                contype=0,
                conaffinity=0,
                density=0.0,
                mass=0.0,
            )
            head_el.add_geom(
                name=f"head_iris_{side}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[0.084, 0.058, z_eye],
                size=[0.0056],
                material=iris_mat.name,
                rgba=iris_rgba,
                group=2,
                contype=0,
                conaffinity=0,
                density=0.0,
                mass=0.0,
            )
            head_el.add_geom(
                name=f"head_pupil_{side}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[0.0875, 0.058, z_eye],
                size=[0.0028],
                material=pupil_mat.name,
                rgba=pupil_rgba,
                group=2,
                contype=0,
                conaffinity=0,
                density=0.0,
                mass=0.0,
            )

    # 10 arterial + 10 venous subcutaneous vessel pairs strictly inside the dermal envelope
    for bname, region_tag, v_rad in VASCULAR_VESSEL_BODIES:
        bmeta = body_meta_map.get(bname)
        body_el = spec.body(bname)
        if bmeta is None or body_el is None or not bmeta.get("mesh_refs"):
            continue
        aabb = bmeta["mesh_refs"][0]["orig_aabb"]
        lo = np.asarray(aabb["min"], dtype=np.float64)
        hi = np.asarray(aabb["max"], dtype=np.float64)
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        y_span = float(hi[1] - lo[1])
        inset = min(0.035, 0.20 * y_span)
        y_lo = float(lo[1]) + inset
        y_hi = float(hi[1]) - inset
        if y_hi <= y_lo + 0.005:
            y_lo, y_hi = float(lo[1]), float(hi[1])

        # Embed vessels just beneath the outer dermal surface (strictly inside envelope).
        x_surf = float(center[0]) + 0.55 * float(half[0])
        z_offset = min(0.012, max(0.006, 0.18 * float(half[2])))

        body_el.add_geom(
            name=f"{bname}_arterial_{region_tag}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[x_surf, y_lo, float(center[2]) + z_offset, x_surf, y_hi, float(center[2]) + z_offset],
            size=[v_rad],
            material=art_mat.name,
            rgba=arterial_rgba,
            group=2,
            contype=0,
            conaffinity=0,
            density=0.0,
            mass=0.0,
        )
        body_el.add_geom(
            name=f"{bname}_venous_{region_tag}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[x_surf, y_lo, float(center[2]) - z_offset, x_surf, y_hi, float(center[2]) - z_offset],
            size=[v_rad],
            material=ven_mat.name,
            rgba=venous_rgba,
            group=2,
            contype=0,
            conaffinity=0,
            density=0.0,
            mass=0.0,
        )


def _add_covering_geoms(
    spec: mujoco.MjSpec,
    rig_manifest: dict[str, Any],
    *,
    covering: str,
    hair_pigment: str = "obsidian_black",
    iris_pigment: str = "cyan_sensor",
) -> None:
    """Attach strictly non-colliding, massless visual covering geoms for ``covering``."""
    if covering == "none":
        return

    style = COVERING_STYLE[covering]
    shell_rgba = list(style["shell_rgba"])
    trim_rgba = list(style["trim_rgba"])
    shell_mat = spec.add_material(
        name=str(style["shell_mat"]),
        rgba=shell_rgba,
        metallic=float(style["shell_metallic"]),
        roughness=float(style["shell_roughness"]),
        specular=float(style["shell_specular"]),
    )
    trim_mat = spec.add_material(
        name=str(style["trim_mat"]),
        rgba=trim_rgba,
        metallic=float(style["trim_metallic"]),
        roughness=float(style["trim_roughness"]),
        specular=float(style["trim_specular"]),
    )

    shell_suffix = str(style["shell_suffix"])
    collar_suffix = str(style["collar_suffix"])
    pad_scale = float(style["pad_scale"])

    fairing_bodies: list[tuple[str, str, float]] = list(POLYMER_FAIRING_BODIES)
    if bool(style["include_neck"]):
        fairing_bodies.append(("neck", "capsule", 0.014))

    body_meta_map = {str(b["name"]): b for b in rig_manifest["bodies"]}
    for bname, shape, base_pad in fairing_bodies:
        bmeta = body_meta_map.get(bname)
        body_el = spec.body(bname)
        if bmeta is None or body_el is None or not bmeta.get("mesh_refs"):
            continue

        aabb = bmeta["mesh_refs"][0]["orig_aabb"]
        lo = np.asarray(aabb["min"], dtype=np.float64)
        hi = np.asarray(aabb["max"], dtype=np.float64)
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        pad = base_pad * pad_scale

        if shape == "ellipsoid":
            if covering == "bioprinted_skin" and bname == "head":
                radii = (half + np.array([0.014, 0.012, 0.012])).tolist()
                ellip_pos = (center + np.array([0.004, -0.002, 0.0])).tolist()
            else:
                radii = (half + pad).tolist()
                ellip_pos = center.tolist()
            body_el.add_geom(
                name=f"{bname}{shell_suffix}",
                type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                pos=ellip_pos,
                size=radii,
                material=shell_mat.name,
                rgba=shell_rgba,
                group=2,
                contype=0,
                conaffinity=0,
                density=0.0,
                mass=0.0,
            )
        else:
            # Longitudinal axis is Y in Anthro-01 local limb frames
            radius = float(max(half[0], half[2]) + pad)
            y_lo = float(lo[1]) + 0.03
            y_hi = float(hi[1]) - 0.03
            if y_hi <= y_lo:
                y_lo, y_hi = float(lo[1]), float(hi[1])
            body_el.add_geom(
                name=f"{bname}{shell_suffix}",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[
                    float(center[0]),
                    y_lo,
                    float(center[2]),
                    float(center[0]),
                    y_hi,
                    float(center[2]),
                ],
                size=[radius],
                material=shell_mat.name,
                rgba=shell_rgba,
                group=2,
                contype=0,
                conaffinity=0,
                density=0.0,
                mass=0.0,
            )
            # Proximal trim collar band (or distal wrist cuff stop on ulna_r/ulna_l)
            if covering == "bioprinted_skin":
                if bname in WRIST_CUFF_STOP_BODIES:
                    cuff_y = float(lo[1]) + 0.025
                    body_el.add_geom(
                        name=f"{bname}{collar_suffix}",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        pos=[float(center[0]), cuff_y, float(center[2])],
                        quat=[0.70710678, 0.70710678, 0.0, 0.0],
                        size=[radius + 0.002, 0.010],
                        material=trim_mat.name,
                        rgba=trim_rgba,
                        group=2,
                        contype=0,
                        conaffinity=0,
                        density=0.0,
                        mass=0.0,
                    )
            elif bname != "neck":
                collar_y = float(hi[1]) - 0.045
                body_el.add_geom(
                    name=f"{bname}{collar_suffix}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[float(center[0]), collar_y, float(center[2])],
                    quat=[0.70710678, 0.70710678, 0.0, 0.0],
                    size=[radius + 0.002, 0.012],
                    material=trim_mat.name,
                    rgba=trim_rgba,
                    group=2,
                    contype=0,
                    conaffinity=0,
                    density=0.0,
                    mass=0.0,
                )

    if covering == "bioprinted_skin":
        _add_bioprinted_skin_details(
            spec,
            rig_manifest,
            hair_pigment=hair_pigment,
            iris_pigment=iris_pigment,
        )


def _add_pelvis_weld_stand(
    spec: mujoco.MjSpec,
    rig_manifest: dict[str, Any],
) -> None:
    base_model = spec.compile()
    base_data = mujoco.MjData(base_model)
    q_stand = _build_standing_qpos_from_manifest(rig_manifest)
    anthro_nq = len(q_stand)
    if base_model.nq < anthro_nq:
        raise ValueError(
            f"Cannot weld pelvis: model nq={base_model.nq} < standing qpos len {anthro_nq}"
        )
    base_data.qpos[:anthro_nq] = q_stand
    mujoco.mj_fwdPosition(base_model, base_data)
    pelvis_pos = base_data.body("pelvis").xpos.copy()
    pelvis_quat = base_data.body("pelvis").xquat.copy()

    eq = spec.add_equality()
    eq.name = "pelvis_weld_stand"
    eq.type = mujoco.mjtEq.mjEQ_WELD
    eq.objtype = mujoco.mjtObj.mjOBJ_BODY
    eq.name1 = "world"
    eq.name2 = "pelvis"
    eq.data[0:3] = [0.0, 0.0, 0.0]
    eq.data[3:6] = pelvis_pos.tolist()
    eq.data[6:10] = pelvis_quat.tolist()
    eq.data[10] = 1.0
    eq.solref = [0.005, 1.0]
    eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]


def _add_stand_neutral_keyframe(
    spec: mujoco.MjSpec,
    rig_manifest: dict[str, Any],
    *,
    strip_freejoint: bool,
    extra_prop_qpos: tuple[float, ...] | list[float] = (),
    extra_prop_nv: int = 0,
) -> None:
    """Add a grounded ``stand_neutral`` keyframe matching ``build_standing_qpos``."""
    q_stand = _build_standing_qpos_from_manifest(rig_manifest)
    qpos_key = (q_stand[7:].tolist() if strip_freejoint else q_stand.tolist()) + [
        float(v) for v in extra_prop_qpos
    ]
    nv = int(rig_manifest["model_summary"]["nv"]) - (6 if strip_freejoint else 0) + int(
        extra_prop_nv
    )
    nu = int(rig_manifest["model_summary"]["nu"])
    spec.add_key(
        name="stand_neutral",
        time=0.0,
        qpos=qpos_key,
        qvel=[0.0] * nv,
        act=[0.05] * nu,
        ctrl=[0.05] * nu,
    )


def resolve_default_prop_positions(
    *,
    include_workbench: bool,
    include_tote: bool,
    include_prop: bool,
    workbench_pos: tuple[float, float, float] = DEFAULT_WORKBENCH_POS,
    tote_pos: tuple[float, float, float] | None = None,
    prop_pos: tuple[float, float, float] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute default tote and grasp prop poses (waist-height when workbench enabled)."""
    if tote_pos is not None:
        resolved_tote = (float(tote_pos[0]), float(tote_pos[1]), float(tote_pos[2]))
    elif include_workbench:
        wx, wy, wz = (float(workbench_pos[0]), float(workbench_pos[1]), float(workbench_pos[2]))
        tote_x = wx - 0.16 if include_prop else wx
        resolved_tote = (tote_x, wy + 0.04, wz + WORKBENCH_SURFACE_Z)
    else:
        resolved_tote = DEFAULT_FLOOR_TOTE_POS

    if prop_pos is not None:
        resolved_prop = (float(prop_pos[0]), float(prop_pos[1]), float(prop_pos[2]))
    elif include_workbench:
        wx, wy, wz = (float(workbench_pos[0]), float(workbench_pos[1]), float(workbench_pos[2]))
        prop_x = wx + 0.20 if include_tote else wx
        resolved_prop = (prop_x, wy + 0.12, wz + WORKBENCH_SURFACE_Z)
    else:
        resolved_prop = DEFAULT_FLOOR_PROP_POS

    return resolved_tote, resolved_prop


def build_anthro_visual_spec(
    *,
    lod: str = "lod1",
    covering: str = "none",
    hair_pigment: str = "obsidian_black",
    iris_pigment: str = "cyan_sensor",
    include_tote: bool = False,
    tote_pos: tuple[float, float, float] | None = None,
    include_workbench: bool = False,
    workbench_pos: tuple[float, float, float] = DEFAULT_WORKBENCH_POS,
    include_prop: bool = False,
    prop_pos: tuple[float, float, float] | None = None,
    dynamic_props: bool = False,
    pelvis_weld_stand: bool = False,
    strip_freejoint: bool = False,
    include_floor: bool = True,
    clamp_tendon_alpha: bool = True,
    add_stand_keyframe: bool = True,
) -> mujoco.MjSpec:
    """Build an in-memory ``mujoco.MjSpec`` for Anthro-01 with visual meshes and optional props."""
    if lod not in VALID_LODS:
        raise ValueError(f"Unsupported lod {lod!r}; expected one of: {VALID_LODS}")
    if covering not in COVERING_MODES:
        raise ValueError(
            f"Unsupported covering {covering!r}; expected one of: {COVERING_MODES}"
        )
    if hair_pigment not in HAIR_PIGMENT_RGBA:
        raise ValueError(
            f"Unsupported hair_pigment {hair_pigment!r}; expected one of: {HAIR_PIGMENTS}"
        )
    if iris_pigment not in IRIS_PIGMENT_RGBA:
        raise ValueError(
            f"Unsupported iris_pigment {iris_pigment!r}; expected one of: {IRIS_PIGMENTS}"
        )

    rig_manifest = _load_rig_manifest(DEFAULT_RIG_MANIFEST)
    spec = mujoco.MjSpec.from_file(str(DEFAULT_PHYSICS_XML))
    spec.modelname = "anthro01_visual"

    if clamp_tendon_alpha:
        _clamp_tendon_rgba(spec, DEFAULT_PHYSICS_XML)

    if not include_floor:
        floor_geom = spec.geom("floor")
        if floor_geom is not None:
            spec.delete(floor_geom)

    if strip_freejoint:
        root_joint = spec.joint("root")
        if root_joint is not None:
            spec.delete(root_joint)

    _add_visual_bone_meshes(spec, rig_manifest, lod, DEFAULT_PHYSICS_XML.parent)
    _add_covering_geoms(
        spec,
        rig_manifest,
        covering=covering,
        hair_pigment=hair_pigment,
        iris_pigment=iris_pigment,
    )

    resolved_tote_pos, resolved_prop_pos = resolve_default_prop_positions(
        include_workbench=include_workbench,
        include_tote=include_tote,
        include_prop=include_prop,
        workbench_pos=workbench_pos,
        tote_pos=tote_pos,
        prop_pos=prop_pos,
    )

    extra_prop_qpos: list[float] = []
    extra_prop_nv = 0

    if include_workbench:
        if not DEFAULT_WORKBENCH_XML.is_file():
            raise FileNotFoundError(
                f"Missing workbench_table XML: {DEFAULT_WORKBENCH_XML}"
            )
        wb_spec = mujoco.MjSpec.from_file(str(DEFAULT_WORKBENCH_XML))
        wb_frame = spec.worldbody.add_frame(
            name="workbench_mount",
            pos=[float(workbench_pos[0]), float(workbench_pos[1]), float(workbench_pos[2])],
            quat=list(DEFAULT_WORKBENCH_QUAT),
        )
        spec.attach(wb_spec, frame=wb_frame, prefix="workbench_")

    if include_tote:
        if not DEFAULT_TOTE_XML.is_file():
            raise FileNotFoundError(f"Missing calibration_tote XML: {DEFAULT_TOTE_XML}")
        tote_spec = mujoco.MjSpec.from_file(str(DEFAULT_TOTE_XML))
        tote_quat = list(DEFAULT_WORKBENCH_QUAT) if include_workbench else [1.0, 0.0, 0.0, 0.0]
        if dynamic_props:
            tote_root = tote_spec.worldbody.first_body()
            tote_root.add_freejoint(name="freejoint")
            extra_prop_qpos.extend(
                [
                    resolved_tote_pos[0],
                    resolved_tote_pos[1],
                    resolved_tote_pos[2],
                    *tote_quat,
                ]
            )
            extra_prop_nv += 6
        mount_frame = spec.worldbody.add_frame(
            name="tote_mount",
            pos=[resolved_tote_pos[0], resolved_tote_pos[1], resolved_tote_pos[2]],
            quat=tote_quat,
        )
        spec.attach(tote_spec, frame=mount_frame, prefix="tote_")

    if include_prop:
        if not DEFAULT_PROP_XML.is_file():
            raise FileNotFoundError(f"Missing calibration_vial XML: {DEFAULT_PROP_XML}")
        prop_spec = mujoco.MjSpec.from_file(str(DEFAULT_PROP_XML))
        prop_quat = [1.0, 0.0, 0.0, 0.0]
        if dynamic_props:
            prop_root = prop_spec.worldbody.first_body()
            prop_root.add_freejoint(name="freejoint")
            extra_prop_qpos.extend(
                [
                    resolved_prop_pos[0],
                    resolved_prop_pos[1],
                    resolved_prop_pos[2],
                    *prop_quat,
                ]
            )
            extra_prop_nv += 6
        prop_frame = spec.worldbody.add_frame(
            name="prop_mount",
            pos=[resolved_prop_pos[0], resolved_prop_pos[1], resolved_prop_pos[2]],
            quat=prop_quat,
        )
        spec.attach(prop_spec, frame=prop_frame, prefix="prop_")

    if pelvis_weld_stand and not strip_freejoint:
        _add_pelvis_weld_stand(spec, rig_manifest)

    if add_stand_keyframe:
        _add_stand_neutral_keyframe(
            spec,
            rig_manifest,
            strip_freejoint=strip_freejoint,
            extra_prop_qpos=extra_prop_qpos,
            extra_prop_nv=extra_prop_nv,
        )

    return spec


def _resolve_asset_source(
    raw_file: str,
    search_dirs: list[Path],
) -> Path:
    cand = Path(raw_file)
    if cand.is_file():
        return cand.resolve()
    for base in search_dirs:
        joined = base / raw_file
        if joined.is_file():
            return joined.resolve()
    raise FileNotFoundError(f"Cannot locate asset file {raw_file!r} in {search_dirs}")


def write_composed_xml(out_xml: Path, **kwargs: Any) -> Path:
    """Compile/stage assets into ``out_xml.parent / 'assets'`` and write portable XML."""
    out_path = Path(out_xml).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    assets_dir = out_path.parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    spec = build_anthro_visual_spec(**kwargs)

    mesh_search_dirs = [
        DEFAULT_PHYSICS_XML.parent / "meshes",
        DEFAULT_PHYSICS_XML.parent,
        DEFAULT_TOTE_XML.parent / "meshes",
        DEFAULT_TOTE_XML.parent,
        DEFAULT_WORKBENCH_XML.parent / "meshes",
        DEFAULT_WORKBENCH_XML.parent,
        DEFAULT_PROP_XML.parent / "meshes",
        DEFAULT_PROP_XML.parent,
    ]
    tex_search_dirs = [
        DEFAULT_TOTE_XML.parent / "textures",
        DEFAULT_TOTE_XML.parent,
        DEFAULT_WORKBENCH_XML.parent / "textures",
        DEFAULT_WORKBENCH_XML.parent,
        DEFAULT_PROP_XML.parent / "textures",
        DEFAULT_PROP_XML.parent,
        DEFAULT_PHYSICS_XML.parent,
    ]

    for mesh in spec.meshes:
        if not mesh.file:
            continue
        src = _resolve_asset_source(mesh.file, mesh_search_dirs)
        dst = assets_dir / src.name
        if (
            not dst.exists()
            or dst.stat().st_size != src.stat().st_size
            or dst.stat().st_mtime_ns != src.stat().st_mtime_ns
        ):
            shutil.copy2(src, dst)

    for tex in spec.textures:
        if not tex.file:
            continue
        src = _resolve_asset_source(tex.file, tex_search_dirs)
        dst = assets_dir / src.name
        if (
            not dst.exists()
            or dst.stat().st_size != src.stat().st_size
            or dst.stat().st_mtime_ns != src.stat().st_mtime_ns
        ):
            shutil.copy2(src, dst)

    raw_xml = spec.to_xml()
    root = ET.fromstring(raw_xml)
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("meshdir", "assets")
    compiler.set("texturedir", "assets")

    for tag in ("mesh", "texture"):
        for el in root.findall(f"./asset/{tag}"):
            fpath = el.get("file")
            if fpath:
                el.set("file", Path(fpath).name)

    ET.indent(root, space="  ")
    xml_text = ET.tostring(root, encoding="unicode") + "\n"
    if not xml_text.isascii():
        raise ValueError("Composed XML contains non-ASCII characters")
    match = FORBIDDEN_PATH_RE.search(xml_text)
    if match:
        raise ValueError(
            f"Composed XML contains forbidden host path substring: {match.group(0)!r}"
        )

    out_path.write_text(xml_text, encoding="ascii")
    # Verify loading directly from disk resolves all staged assets
    mujoco.MjModel.from_xml_path(str(out_path))
    return out_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-xml", type=Path, required=True, help="Output MJCF XML path.")
    parser.add_argument("--lod", choices=VALID_LODS, default="lod1")
    parser.add_argument("--covering", choices=COVERING_MODES, default="none")
    parser.add_argument("--hair-pigment", choices=HAIR_PIGMENTS, default="obsidian_black")
    parser.add_argument("--iris-pigment", choices=IRIS_PIGMENTS, default="cyan_sensor")
    parser.add_argument("--include-workbench", action="store_true")
    parser.add_argument(
        "--workbench-pos",
        type=float,
        nargs=3,
        default=DEFAULT_WORKBENCH_POS,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--include-tote", action="store_true")
    parser.add_argument(
        "--tote-pos",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--include-prop", action="store_true")
    parser.add_argument(
        "--prop-pos",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--dynamic-props", action="store_true")
    parser.add_argument("--pelvis-weld-stand", action="store_true")
    parser.add_argument("--strip-freejoint", action="store_true")
    parser.add_argument("--no-floor", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out = write_composed_xml(
        args.out_xml,
        lod=args.lod,
        covering=args.covering,
        hair_pigment=args.hair_pigment,
        iris_pigment=args.iris_pigment,
        include_workbench=args.include_workbench,
        workbench_pos=tuple(args.workbench_pos),
        include_tote=args.include_tote,
        tote_pos=tuple(args.tote_pos) if args.tote_pos is not None else None,
        include_prop=args.include_prop,
        prop_pos=tuple(args.prop_pos) if args.prop_pos is not None else None,
        dynamic_props=args.dynamic_props,
        pelvis_weld_stand=args.pelvis_weld_stand,
        strip_freejoint=args.strip_freejoint,
        include_floor=not args.no_floor,
    )
    print(f"Wrote composed Anthro-01 scene: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
