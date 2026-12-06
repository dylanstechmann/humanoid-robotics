#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco==4.1.0",
#   "numpy>=2.0,<3",
# ]
# ///
"""Procedural MuJoCo 4.1.0 MjSpec scene composer for Anthro-01.

Layers the 86 body-local visual bone meshes (LOD0/LOD1/LOD2), optional
non-colliding ``printed_polymer`` fairing shells, optional ``calibration_tote``
workbench prop, standing pelvis weld, and turntable options on top of canonical
``robots/anthro-01/model/anthro01_physics.xml`` without mutating canonical
model files.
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
DEFAULT_TOTE_XML = (
    REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_tote" / "model.xml"
)

COVERING_MODES: tuple[str, ...] = ("none", "printed_polymer")
VALID_LODS: tuple[str, ...] = ("lod0", "lod1", "lod2")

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

# Fairing bodies for printed_polymer mode: (body_name, geom_shape, extra_radius_m)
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


def _load_rig_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "humanoid-robotics/anthro-rig/1":
        raise ValueError(f"Unexpected rig-manifest schema: {data.get('schema')!r}")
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
        spec.add_mesh(name=mname, file=str(mesh_file), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)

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


def _add_printed_polymer_coverings(
    spec: mujoco.MjSpec,
    rig_manifest: dict[str, Any],
) -> None:
    shell_mat = spec.add_material(
        name="anthro_polymer_shell",
        rgba=list(POLYMER_SHELL_RGBA),
        metallic=0.05,
        roughness=0.40,
        specular=0.40,
    )
    trim_mat = spec.add_material(
        name="anthro_polymer_trim",
        rgba=list(POLYMER_TRIM_RGBA),
        metallic=0.05,
        roughness=0.42,
        specular=0.40,
    )

    body_meta_map = {str(b["name"]): b for b in rig_manifest["bodies"]}
    for bname, shape, pad in POLYMER_FAIRING_BODIES:
        bmeta = body_meta_map.get(bname)
        body_el = spec.body(bname)
        if bmeta is None or body_el is None or not bmeta.get("mesh_refs"):
            continue

        aabb = bmeta["mesh_refs"][0]["orig_aabb"]
        lo = np.asarray(aabb["min"], dtype=np.float64)
        hi = np.asarray(aabb["max"], dtype=np.float64)
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)

        if shape == "ellipsoid":
            radii = (half + pad).tolist()
            body_el.add_geom(
                name=f"{bname}_polymer_shell",
                type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                pos=center.tolist(),
                size=radii,
                material=shell_mat.name,
                rgba=list(POLYMER_SHELL_RGBA),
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
                name=f"{bname}_polymer_shell",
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
                rgba=list(POLYMER_SHELL_RGBA),
                group=2,
                contype=0,
                conaffinity=0,
                density=0.0,
                mass=0.0,
            )
            # Small proximal trim collar band
            collar_y = float(hi[1]) - 0.045
            body_el.add_geom(
                name=f"{bname}_polymer_collar",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[float(center[0]), collar_y, float(center[2])],
                quat=[0.70710678, 0.70710678, 0.0, 0.0],
                size=[radius + 0.002, 0.012],
                material=trim_mat.name,
                rgba=list(POLYMER_TRIM_RGBA),
                group=2,
                contype=0,
                conaffinity=0,
                density=0.0,
                mass=0.0,
            )


def _add_pelvis_weld_stand(
    spec: mujoco.MjSpec,
    rig_manifest: dict[str, Any],
) -> None:
    base_model = spec.compile()
    base_data = mujoco.MjData(base_model)
    q_stand = _build_standing_qpos_from_manifest(rig_manifest)
    if base_model.nq != len(q_stand):
        raise ValueError(
            f"Cannot weld pelvis: model nq={base_model.nq} != standing qpos len {len(q_stand)}"
        )
    base_data.qpos[:] = q_stand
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


def build_anthro_visual_spec(
    *,
    lod: str = "lod1",
    covering: str = "none",
    include_tote: bool = False,
    tote_pos: tuple[float, float, float] = (0.0, -0.48, 0.0),
    pelvis_weld_stand: bool = False,
    strip_freejoint: bool = False,
    include_floor: bool = True,
) -> mujoco.MjSpec:
    """Build an in-memory ``mujoco.MjSpec`` for Anthro-01 with visual meshes and optional props."""
    if lod not in VALID_LODS:
        raise ValueError(f"Unsupported lod {lod!r}; expected one of: {VALID_LODS}")
    if covering not in COVERING_MODES:
        raise ValueError(
            f"Unsupported covering {covering!r}; expected one of: {COVERING_MODES}"
        )

    rig_manifest = _load_rig_manifest(DEFAULT_RIG_MANIFEST)
    spec = mujoco.MjSpec.from_file(str(DEFAULT_PHYSICS_XML))
    spec.modelname = "anthro01_visual"

    if not include_floor:
        floor_geom = spec.geom("floor")
        if floor_geom is not None:
            spec.delete(floor_geom)

    if strip_freejoint:
        root_joint = spec.joint("root")
        if root_joint is not None:
            spec.delete(root_joint)

    _add_visual_bone_meshes(spec, rig_manifest, lod, DEFAULT_PHYSICS_XML.parent)

    if covering == "printed_polymer":
        _add_printed_polymer_coverings(spec, rig_manifest)

    if include_tote:
        if not DEFAULT_TOTE_XML.is_file():
            raise FileNotFoundError(f"Missing calibration_tote XML: {DEFAULT_TOTE_XML}")
        tote_spec = mujoco.MjSpec.from_file(str(DEFAULT_TOTE_XML))
        mount_frame = spec.worldbody.add_frame(
            name="tote_mount",
            pos=[float(tote_pos[0]), float(tote_pos[1]), float(tote_pos[2])],
            quat=[1.0, 0.0, 0.0, 0.0],
        )
        spec.attach(tote_spec, frame=mount_frame, prefix="tote_")

    if pelvis_weld_stand and not strip_freejoint:
        _add_pelvis_weld_stand(spec, rig_manifest)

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
    ]
    tex_search_dirs = [
        DEFAULT_TOTE_XML.parent / "textures",
        DEFAULT_TOTE_XML.parent,
        DEFAULT_PHYSICS_XML.parent,
    ]

    for mesh in spec.meshes:
        if not mesh.file:
            continue
        src = _resolve_asset_source(mesh.file, mesh_search_dirs)
        dst = assets_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)

    for tex in spec.textures:
        if not tex.file:
            continue
        src = _resolve_asset_source(tex.file, tex_search_dirs)
        dst = assets_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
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
    parser.add_argument("--include-tote", action="store_true")
    parser.add_argument(
        "--tote-pos",
        type=float,
        nargs=3,
        default=(0.0, -0.48, 0.0),
        metavar=("X", "Y", "Z"),
    )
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
        include_tote=args.include_tote,
        tote_pos=tuple(args.tote_pos),
        pelvis_weld_stand=args.pelvis_weld_stand,
        strip_freejoint=args.strip_freejoint,
        include_floor=not args.no_floor,
    )
    print(f"Wrote composed Anthro-01 scene: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
