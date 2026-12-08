#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "myo-sim==0.2.5",
#   "mujoco==4.1.0",
#   "trimesh==5.2.2",
#   "fast-simplification==0.2.0",
#   "numpy==2.5.5",
# ]
# [tool.uv]
# override-dependencies = ["mujoco==4.1.0"]
# ///
"""Deterministic model builder for Anthro-01 endoskeleton assets.

Builds the simulation-only MuJoCo 4.1.0 physics model, body-local decimated
visual bone meshes (LOD0/LOD1/LOD2), rig manifest, and SHA-256 build manifest
from upstream MyoHub/myo_sim (myo-sim==0.2.5, myofullbody, Apache-2.0).

Usage:
  uv run --no-project tools/anthro/build_anthro_model.py emit
  uv run --no-project tools/anthro/build_anthro_model.py check
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import warnings
import xml.etree.ElementTree as ET

import fast_simplification
import mujoco
import myo_sim
from myo_sim.build.compose import build_spec, sanitize_spec_xml
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings
from myo_sim.physics.muscle_groups import MUSCLE_FMG
import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "robots" / "anthro-01" / "model"

RIG_SCHEMA = "humanoid-robotics/anthro-rig/1"
BUILD_MANIFEST_SCHEMA = "humanoid-robotics/anthro-build-manifest/1"

TOTAL_BUDGET_BYTES = 4 * 1024 * 1024  # 4.0 MiB
PHYSICS_XML_BUDGET_BYTES = 3 * 1024 * 1024  # 3.0 MiB
PARITY_TOL = 1e-9

ORIENT_ATTRS = ("quat", "euler", "axisangle", "xyaxes", "zaxis")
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

# Axial/girdle/spine/ribcage bodies mapped to carbon-fiber composite.
CARBON_BODIES = frozenset(
    {
        "sacrum",
        "lumbar5",
        "Abdomen",
        "lumbar4",
        "lumbar3",
        "lumbar2",
        "lumbar1",
        "torso",
        "head_attach",
        "neck",
        "Arm_attachment",
        "chest_r",
        "cervical_spine",
        "clavicle_r",
        "clavphant_r",
        "scapula_r",
        "scapphant_r",
        "clavicle_l",
        "clavphant_l",
        "scapula_l",
        "scapphant_l",
    }
)

SKULL_SENSOR_BODIES = frozenset({"head"})

# Tokens identifying small hand, wrist, carpal, metacarpal, phalanx, and patella
# bones that receive a protected triangle floor during decimation.
SMALL_BONE_TOKENS = (
    "thumb",
    "proxph",
    "midph",
    "distph",
    "mc_",
    "carpal",
    "scaphoid",
    "lunate",
    "triquetrum",
    "pisiform",
    "trapez",
    "capitate",
    "hamate",
    "patella",
)

# Decimation tiers:
#   (lod_name, target_total_tris, small_floor, large_floor, hard_min_small,
#    comp_struct_floor, comp_tiny_floor, min_aabb_retention, comp_target_retention, torso_floor)
LOD_CONFIGS = (
    ("lod0", 39000, 100, 135, 48, 56, 12, 0.85, 0.88, 3600),
    ("lod1", 14500, 50, 86, 28, 30, 8, 0.80, 0.88, 1400),
    ("lod2", 4600, 24, 32, 16, 12, 6, 0.65, 0.78, 1200),
)

MULTI_COMP_MAX_SHARE = 0.35
TINY_COMP_FACE_THRESHOLD = 40
WELD_DIGITS_VERTEX = 5
MIN_TRI_AREA = 1e-14
MAX_ASPECT_RATIO = 40.0
SELECT_ASPECT_RATIO = 38.0
MAX_SLIVER_FRACTION = 0.01
MAX_AABB_OVERSHOOT_M = 0.002
TORSO_MAX_EDGE_M = 0.040
TORSO_MIN_STERNUM_TRIS = {"lod0": 650, "lod1": 350, "lod2": 200}

# Exact 20 anatomical landmark sites spanning cervical/torso, bilateral
# shoulders/elbows/wrists, bilateral thumb/index/pinky fingertips, and
# bilateral knees/ankles/toes.
GOLDEN_SAMPLE_SITES = (
    "C7_marker_r",
    "chest",
    "Shoulder_marker_r",
    "Shoulder_marker_l",
    "Elbow_Lateral_marker_r",
    "Elbow_Lateral_marker_l",
    "Radius_marker_r",
    "Radius_marker_l",
    "THtip_r",
    "IFtip_r",
    "LFtip_r",
    "THtip_l",
    "IFtip_l",
    "LFtip_l",
    "knee_r",
    "knee_l",
    "ankle_r",
    "ankle_l",
    "toe_r",
    "toe_l",
)

JOINT_TYPE_NAMES = {
    int(mujoco.mjtJoint.mjJNT_FREE): "free",
    int(mujoco.mjtJoint.mjJNT_BALL): "ball",
    int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
    int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
}

GOLDEN_RANDOM_SEED = 20261204
NUM_RANDOM_GOLDEN_POSES = 8


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _round_float(value: float, digits: int = 8) -> float:
    val = round(float(value), digits)
    return _clean_zero(val)


def _round_vec(values, digits: int = 8) -> list[float]:
    return [_round_float(v, digits) for v in values]


def _fmt_vec_exact(values) -> str:
    return " ".join(f"{_clean_zero(float(v)):.17g}" for v in values)


def _fmt_obj_coord(value: float) -> str:
    s = f"{float(value):.5f}"
    return "0.00000" if s == "-0.00000" else s


def _material_class_for_body(name: str) -> str:
    if name in SKULL_SENSOR_BODIES:
        return "skull_sensor"
    if name in CARBON_BODIES:
        return "carbon"
    return "titanium"


def _is_small_bone(body_name: str) -> bool:
    low = body_name.lower()
    return any(tok in low for tok in SMALL_BONE_TOKENS)


def _muscle_group_for_actuator(name: str) -> str:
    if name in MUSCLE_FMG:
        return MUSCLE_FMG[name]
    if name.endswith("_r") or name.endswith("_l"):
        base = name[:-2]
        if base in MUSCLE_FMG:
            return MUSCLE_FMG[base]
    raise KeyError(f"Unmapped muscle actuator group for {name!r}")


def _axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    unit = axis / norm
    half = 0.5 * angle
    s = math.sin(half)
    return np.array([math.cos(half), unit[0] * s, unit[1] * s, unit[2] * s], dtype=np.float64)


def _quat_sign_invariant_max_diff(q1: np.ndarray, q2: np.ndarray) -> float:
    same = np.abs(q1 - q2).max(axis=-1)
    flipped = np.abs(q1 + q2).max(axis=-1)
    return float(np.minimum(same, flipped).max())


def _assert_clean_ascii_and_no_host_paths(text: str, label: str) -> None:
    if not text.isascii():
        raise ValueError(f"{label} contains non-ASCII characters")
    match = FORBIDDEN_PATH_RE.search(text)
    if match:
        raise ValueError(f"{label} contains forbidden host path substring: {match.group(0)!r}")


@contextlib.contextmanager
def _redirect_mujoco_warnings():
    """Route MuJoCo C warnings away from MUJOCO_LOG.TXT in the working directory."""
    def _handler(message: str) -> None:
        if "empty prefix" in message:
            return
        print(f"MuJoCo warning: {message}", file=sys.stderr)

    prev = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(_handler)
    try:
        yield
    finally:
        mujoco.set_mju_user_warning(prev)


def _compile_reference_model() -> tuple[mujoco.MjSpec, mujoco.MjModel]:
    with _redirect_mujoco_warnings(), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        spec = build_spec("myofullbody")
        ref_model = spec.compile()
    return spec, ref_model


def build_physics_xml(spec: mujoco.MjSpec, ref_model: mujoco.MjModel) -> tuple[str, mujoco.MjModel]:
    """Emit mesh-free MuJoCo 4.1.0 physics XML and assert exact compiled parity."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw_xml = spec.to_xml()

    clean_xml = sanitize_spec_xml(raw_xml, asset_dir=None, model=ref_model)
    root = ET.fromstring(clean_xml)
    root.set("model", "anthro01_physics")

    # Strip host-specific compiler paths.
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)

    # Strip <mesh> assets and any external file-backed textures.
    asset = root.find("asset")
    removed_textures: set[str] = set()
    if asset is not None:
        for child in list(asset):
            if child.tag == "mesh":
                asset.remove(child)
            elif child.tag == "texture" and "file" in child.attrib:
                tex_name = child.get("name")
                if tex_name:
                    removed_textures.add(tex_name)
                asset.remove(child)
        for child in list(asset):
            if child.tag == "material" and child.get("texture") in removed_textures:
                child.attrib.pop("texture", None)

    # Collect tendon wrap geom names and explicit contact pair geom names
    # BEFORE stripping visual mesh geoms so we can assert zero physics geoms are lost.
    wrap_geom_names: set[str] = set()
    for spatial in root.findall("./tendon/spatial"):
        for g in spatial.findall("geom"):
            gname = g.get("geom")
            if gname:
                wrap_geom_names.add(gname)

    pair_geom_names: set[str] = set()
    for pair in root.findall("./contact/pair"):
        for attr in ("geom1", "geom2"):
            gname = pair.get(attr)
            if gname:
                pair_geom_names.add(gname)

    # Unwrap <frame> elements inside <worldbody> because compiled ref_model
    # body_pos/body_quat already incorporate enclosing frame transforms.
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Missing <worldbody> in composed spec XML")

    for parent in list(worldbody.iter()):
        for child in list(parent):
            if child.tag == "frame":
                insert_at = list(parent).index(child)
                parent.remove(child)
                for grand in list(child):
                    parent.insert(insert_at, grand)
                    insert_at += 1

    # Sync exact body pos/quat and explicit <inertial> on every non-world body.
    body_els = list(worldbody.iter("body"))
    if len(body_els) != ref_model.nbody - 1:
        raise ValueError(f"Expected {ref_model.nbody - 1} XML bodies, got {len(body_els)}")

    for b in range(1, ref_model.nbody):
        bname = mujoco.mj_id2name(ref_model, mujoco.mjtObj.mjOBJ_BODY, b)
        bel = body_els[b - 1]
        if bel.get("name") != bname:
            raise ValueError(f"Body order mismatch at {b}: XML={bel.get('name')!r}, ref={bname!r}")

        bel.set("pos", _fmt_vec_exact(ref_model.body_pos[b]))
        for oa in ORIENT_ATTRS:
            bel.attrib.pop(oa, None)
        bel.set("quat", _fmt_vec_exact(ref_model.body_quat[b]))

        existing_in = bel.find("inertial")
        if existing_in is not None:
            bel.remove(existing_in)
        in_el = ET.Element("inertial")
        in_el.set("pos", _fmt_vec_exact(ref_model.body_ipos[b]))
        in_el.set("quat", _fmt_vec_exact(ref_model.body_iquat[b]))
        in_el.set("mass", f"{_clean_zero(float(ref_model.body_mass[b])):.17g}")
        in_el.set("diaginertia", _fmt_vec_exact(ref_model.body_inertia[b]))
        bel.insert(0, in_el)

    # Sync exact joint parameters.
    jnt_els = [el for el in worldbody.iter() if el.tag in ("joint", "freejoint")]
    if len(jnt_els) != ref_model.njnt:
        raise ValueError(f"Expected {ref_model.njnt} XML joints, got {len(jnt_els)}")

    for j in range(ref_model.njnt):
        jel = jnt_els[j]
        jtype = int(ref_model.jnt_type[j])
        if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        jel.set("pos", _fmt_vec_exact(ref_model.jnt_pos[j]))
        if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            jel.set("axis", _fmt_vec_exact(ref_model.jnt_axis[j]))
        if ref_model.jnt_limited[j]:
            jel.set("range", _fmt_vec_exact(ref_model.jnt_range[j]))

    # Sync exact site pos/quat.
    site_els = list(worldbody.iter("site"))
    if len(site_els) != ref_model.nsite:
        raise ValueError(f"Expected {ref_model.nsite} XML sites, got {len(site_els)}")

    for s in range(ref_model.nsite):
        sel = site_els[s]
        sel.set("pos", _fmt_vec_exact(ref_model.site_pos[s]))
        for oa in ORIENT_ATTRS:
            sel.attrib.pop(oa, None)
        sel.set("quat", _fmt_vec_exact(ref_model.site_quat[s]))

    # Strip ONLY non-colliding, non-wrap visual mesh geoms; sync exact params on all remaining geoms.
    geom_els = list(worldbody.iter("geom"))
    if len(geom_els) != ref_model.ngeom:
        raise ValueError(f"Expected {ref_model.ngeom} XML geoms, got {len(geom_els)}")

    parent_map = {child: parent for parent in root.iter() for child in parent}
    for g in range(ref_model.ngeom):
        gel = geom_els[g]
        gtype = int(ref_model.geom_type[g])
        gname = mujoco.mj_id2name(ref_model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            if int(ref_model.geom_contype[g]) != 0 or int(ref_model.geom_conaffinity[g]) != 0:
                raise ValueError(f"Refusing to strip colliding mesh geom {gname!r}")
            if gname in wrap_geom_names:
                raise ValueError(f"Refusing to strip tendon wrap mesh geom {gname!r}")
            if gname in pair_geom_names:
                raise ValueError(f"Refusing to strip contact-pair mesh geom {gname!r}")
            parent_map[gel].remove(gel)
            continue

        gel.attrib.pop("fromto", None)
        gel.set("pos", _fmt_vec_exact(ref_model.geom_pos[g]))
        for oa in ORIENT_ATTRS:
            gel.attrib.pop(oa, None)
        gel.set("quat", _fmt_vec_exact(ref_model.geom_quat[g]))
        gel.set("contype", str(int(ref_model.geom_contype[g])))
        gel.set("conaffinity", str(int(ref_model.geom_conaffinity[g])))
        sz = ref_model.geom_size[g]
        if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            gel.set("size", _fmt_vec_exact(sz[:1]))
        elif gtype in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            gel.set("size", _fmt_vec_exact(sz[:2]))
        else:
            gel.set("size", _fmt_vec_exact(sz[:3]))

    ET.indent(root, space="  ")
    xml_text = ET.tostring(root, encoding="unicode") + "\n"
    _assert_clean_ascii_and_no_host_paths(xml_text, "anthro01_physics.xml")

    xml_bytes = len(xml_text.encode("utf-8"))
    if xml_bytes > PHYSICS_XML_BUDGET_BYTES:
        raise ValueError(
            f"anthro01_physics.xml exceeds 3.0 MiB budget: {xml_bytes} > {PHYSICS_XML_BUDGET_BYTES}"
        )

    compiled = mujoco.MjModel.from_xml_string(xml_text)
    assert_physics_parity(ref_model, compiled)
    return xml_text, compiled


def assert_physics_parity(ref_model: mujoco.MjModel, new_model: mujoco.MjModel) -> None:
    """Assert stripped XML compiles identically to reference myofullbody within 1e-9."""
    if new_model.nmesh != 0:
        raise AssertionError(f"Expected 0 meshes in stripped XML, got {new_model.nmesh}")

    for attr in ("nbody", "njnt", "nq", "nv", "nu", "ntendon", "nsite", "nwrap", "neq", "nsensor"):
        v_ref = getattr(ref_model, attr)
        v_new = getattr(new_model, attr)
        if v_ref != v_new:
            raise AssertionError(f"Model dimension mismatch for {attr}: ref={v_ref}, new={v_new}")

    ref_data = mujoco.MjData(ref_model)
    new_data = mujoco.MjData(new_model)
    mujoco.mj_forward(ref_model, ref_data)
    mujoco.mj_forward(new_model, new_data)

    array_checks = (
        ("body_mass", ref_model.body_mass, new_model.body_mass, False),
        ("body_inertia", ref_model.body_inertia, new_model.body_inertia, False),
        ("body_ipos", ref_model.body_ipos, new_model.body_ipos, False),
        ("body_iquat", ref_model.body_iquat, new_model.body_iquat, True),
        ("body_pos", ref_model.body_pos, new_model.body_pos, False),
        ("body_quat", ref_model.body_quat, new_model.body_quat, True),
        ("jnt_pos", ref_model.jnt_pos, new_model.jnt_pos, False),
        ("jnt_axis", ref_model.jnt_axis, new_model.jnt_axis, False),
        ("jnt_range", ref_model.jnt_range, new_model.jnt_range, False),
        ("qpos0", ref_model.qpos0, new_model.qpos0, False),
        ("eq_data", ref_model.eq_data, new_model.eq_data, False),
        ("actuator_gainprm", ref_model.actuator_gainprm, new_model.actuator_gainprm, False),
        ("actuator_biasprm", ref_model.actuator_biasprm, new_model.actuator_biasprm, False),
        ("actuator_dynprm", ref_model.actuator_dynprm, new_model.actuator_dynprm, False),
        ("actuator_lengthrange", ref_model.actuator_lengthrange, new_model.actuator_lengthrange, False),
        ("dof_armature", ref_model.dof_armature, new_model.dof_armature, False),
        ("dof_damping", ref_model.dof_damping, new_model.dof_damping, False),
        ("ten_length0", ref_data.ten_length, new_data.ten_length, False),
        ("xpos0", ref_data.xpos, new_data.xpos, False),
        ("xquat0", ref_data.xquat, new_data.xquat, True),
        ("site_xpos0", ref_data.site_xpos, new_data.site_xpos, False),
    )

    for label, a_ref, a_new, is_quat in array_checks:
        diff = _quat_sign_invariant_max_diff(a_ref, a_new) if is_quat else float(np.abs(a_ref - a_new).max())
        if not math.isfinite(diff) or diff > PARITY_TOL:
            raise AssertionError(f"Physics parity failed on {label}: max_abs_diff={diff:.3e} > {PARITY_TOL:.1e}")

    # Verify dynamics parity under tonic muscle excitation too.
    ref_data.ctrl[:] = 0.05
    new_data.ctrl[:] = 0.05
    mujoco.mj_forward(ref_model, ref_data)
    mujoco.mj_forward(new_model, new_data)
    for label, a_ref, a_new in (
        ("qfrc_passive", ref_data.qfrc_passive, new_data.qfrc_passive),
        ("qfrc_actuator", ref_data.qfrc_actuator, new_data.qfrc_actuator),
        ("qacc", ref_data.qacc, new_data.qacc),
    ):
        diff = float(np.abs(a_ref - a_new).max())
        if not math.isfinite(diff) or diff > PARITY_TOL:
            raise AssertionError(f"Dynamics parity failed on {label}: max_abs_diff={diff:.3e} > {PARITY_TOL:.1e}")


def _extract_body_local_meshes(
    ref_model: mujoco.MjModel,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], float, float]:
    """Extract body-local merged visual meshes and standing Z bounds at qpos0."""
    data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, data)

    parts_by_body: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    all_world_z: list[np.ndarray] = []

    for g in range(ref_model.ngeom):
        if int(ref_model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        bid = int(ref_model.geom_bodyid[g])
        bname = mujoco.mj_id2name(ref_model, mujoco.mjtObj.mjOBJ_BODY, bid)
        mid = int(ref_model.geom_dataid[g])

        v_adr = int(ref_model.mesh_vertadr[mid])
        v_num = int(ref_model.mesh_vertnum[mid])
        f_adr = int(ref_model.mesh_faceadr[mid])
        f_num = int(ref_model.mesh_facenum[mid])

        verts = ref_model.mesh_vert[v_adr : v_adr + v_num].astype(np.float64)
        faces = ref_model.mesh_face[f_adr : f_adr + f_num].astype(np.int32)

        gmat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(gmat, ref_model.geom_quat[g])
        gmat = gmat.reshape(3, 3)
        v_body = verts @ gmat.T + ref_model.geom_pos[g]

        # Sanity-check world projection against MuJoCo geom_xpos/geom_xmat.
        bmat = data.xmat[bid].reshape(3, 3)
        v_world_body = v_body @ bmat.T + data.xpos[bid]
        v_world_geom = verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        err = float(np.abs(v_world_body - v_world_geom).max())
        if err > 1e-12:
            raise AssertionError(f"Body-local mesh transform error for {bname}: {err:.3e}")

        all_world_z.append(v_world_body[:, 2])
        parts_by_body.setdefault(bname, []).append((v_body, faces))

    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bname, parts in parts_by_body.items():
        vs: list[np.ndarray] = []
        fs: list[np.ndarray] = []
        offset = 0
        for v_part, f_part in parts:
            vs.append(v_part)
            fs.append(f_part + offset)
            offset += len(v_part)
        merged[bname] = (np.vstack(vs).astype(np.float32), np.vstack(fs).astype(np.int32))

    z_concat = np.concatenate(all_world_z)
    return merged, float(z_concat.min()), float(z_concat.max())


def _tri_aspect_ratios(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (aspect_ratios, areas) where aspect = longest_edge^2 / (2 * area)."""
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    e0 = np.linalg.norm(v1 - v0, axis=1)
    e1 = np.linalg.norm(v2 - v1, axis=1)
    e2 = np.linalg.norm(v0 - v2, axis=1)
    longest = np.maximum(e0, np.maximum(e1, e2))
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        aspect = np.where(area > 1e-18, (longest * longest) / (2.0 * area), np.inf)
    return aspect, area


def _edge_topology_stats(verts: np.ndarray, faces: np.ndarray) -> tuple[int, int, float]:
    """Return (n_boundary_edges, n_nonmanifold_edges, max_edge_len_m)."""
    if len(faces) == 0:
        return 0, 0, 0.0
    edges = np.vstack(
        [
            np.sort(faces[:, [0, 1]], axis=1),
            np.sort(faces[:, [1, 2]], axis=1),
            np.sort(faces[:, [2, 0]], axis=1),
        ]
    )
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    n_bdy = int((counts == 1).sum())
    n_nonman = int((counts > 2).sum())
    v64 = verts.astype(np.float64)
    lens = np.linalg.norm(v64[uniq[:, 1]] - v64[uniq[:, 0]], axis=1)
    return n_bdy, n_nonman, float(lens.max())


def _count_boundary_edges(faces: np.ndarray) -> int:
    if len(faces) == 0:
        return 0
    edges = np.vstack(
        [
            np.sort(faces[:, [0, 1]], axis=1),
            np.sort(faces[:, [1, 2]], axis=1),
            np.sort(faces[:, [2, 0]], axis=1),
        ]
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts == 1).sum())


def _clean_faces_and_compact(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strip degenerate/duplicate faces and compact unreferenced vertices deterministically."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    valid = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    f = f[valid]
    if len(f) == 0:
        return v.astype(np.float32), f
    _, areas = _tri_aspect_ratios(v, f)
    f = f[areas > MIN_TRI_AREA]
    if len(f) == 0:
        return v.astype(np.float32), f
    keys = np.sort(f, axis=1)
    _, first_idx = np.unique(keys, axis=0, return_index=True)
    f = f[np.sort(first_idx)]
    uniq_v, inv = np.unique(f, return_inverse=True)
    return v[uniq_v].astype(np.float32), inv.reshape(-1, 3).astype(np.int32)


def _weld_and_clean_mesh(
    verts: np.ndarray, faces: np.ndarray, digits_vertex: int = WELD_DIGITS_VERTEX
) -> tuple[np.ndarray, np.ndarray]:
    """Weld seam vertices at ~1e-5 m tolerance and remove degenerate/duplicate faces."""
    tm = trimesh.Trimesh(
        vertices=verts.astype(np.float64),
        faces=faces.astype(np.int64),
        process=False,
    )
    tm.merge_vertices(digits_vertex=digits_vertex)
    return _clean_faces_and_compact(np.asarray(tm.vertices), np.asarray(tm.faces))


def _strip_non_watertight_emblem_scraps(
    body_name: str, comps: list[tuple[np.ndarray, np.ndarray]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Strip decorative open-boundary chest emblem and cap scraps from torso.

    Upstream myo_sim thorax.stl embeds a non-watertight 3D MyoSuite logo badge
    and 10 detached flat open letter-cap plates in front of the complete,
    watertight anatomical sternum and costal arch. Keep only the 37 watertight
    anatomical bones whenever they retain the full torso AABB within 0.5 mm.
    """
    if body_name != "torso" or len(comps) <= 1:
        return comps
    wt_comps = [(cv, cf) for cv, cf in comps if _count_boundary_edges(cf) == 0]
    if not wt_comps:
        return comps
    all_v = np.vstack([cv for cv, _ in comps])
    wt_v = np.vstack([cv for cv, _ in wt_comps])
    aabb_diff = max(
        float(np.abs(all_v.min(axis=0) - wt_v.min(axis=0)).max()),
        float(np.abs(all_v.max(axis=0) - wt_v.max(axis=0)).max()),
    )
    if aabb_diff < 5e-4:
        return wt_comps
    return comps


def _flip_sliver_edges(
    verts: np.ndarray,
    faces: np.ndarray,
    aspect_limit: float = MAX_ASPECT_RATIO,
    max_passes: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically flip shared longest edges of high-aspect sliver quads.

    Preserves vertex positions, vertex/face counts, manifoldness, and face
    winding while replacing obtuse diagonals with shorter cross-diagonals.
    """
    v = verts.astype(np.float64)
    f = faces.copy().astype(np.int32)

    def _tri_asp(a: int, b: int, c: int) -> float:
        e0 = float(np.linalg.norm(v[b] - v[a]))
        e1 = float(np.linalg.norm(v[c] - v[b]))
        e2 = float(np.linalg.norm(v[a] - v[c]))
        longest = max(e0, e1, e2)
        area = 0.5 * float(np.linalg.norm(np.cross(v[b] - v[a], v[c] - v[a])))
        return (longest * longest) / (2.0 * area) if area > 1e-18 else float("inf")

    for _ in range(max_passes):
        asp, _ = _tri_aspect_ratios(v, f)
        if float(asp.max()) <= aspect_limit:
            break

        edge_map: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for fi, (a, b, c) in enumerate(f):
            ia, ib, ic = int(a), int(b), int(c)
            for u, w, opp in ((ia, ib, ic), (ib, ic, ia), (ic, ia, ib)):
                key = (u, w) if u < w else (w, u)
                edge_map.setdefault(key, []).append((fi, u, w, opp))

        existing_edges = set(edge_map.keys())
        used_faces: set[int] = set()
        flipped_any = False

        # Deterministic descending sort by aspect ratio, tie-broken by face index.
        order = sorted(range(len(f)), key=lambda idx: (-float(asp[idx]), idx))
        for fi in order:
            if float(asp[fi]) <= aspect_limit:
                break
            if fi in used_faces:
                continue
            a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
            tri_edges = ((a, b, c), (b, c, a), (c, a, b))
            lens = [float(np.linalg.norm(v[u] - v[w])) for u, w, _ in tri_edges]
            u, w, p = tri_edges[int(np.argmax(lens))]
            key = (u, w) if u < w else (w, u)
            adj = edge_map.get(key, [])
            if len(adj) != 2:
                continue
            other = adj[1] if adj[0][0] == fi else adj[0]
            fj, u2, w2, q = other
            if fj in used_faces or p == q:
                continue
            new_key = (p, q) if p < q else (q, p)
            if new_key in existing_edges:
                continue

            if (u2, w2) == (w, u):
                t1 = (p, u, q)
                t2 = (q, w, p)
            else:
                t1 = (p, q, u)
                t2 = (q, p, w)

            n_old1 = np.cross(v[w] - v[u], v[p] - v[u])
            n_old2 = np.cross(v[w2] - v[u2], v[q] - v[u2])
            n_ref = (
                n_old1 / (float(np.linalg.norm(n_old1)) + 1e-18)
                + n_old2 / (float(np.linalg.norm(n_old2)) + 1e-18)
            )
            n_new1 = np.cross(v[t1[1]] - v[t1[0]], v[t1[2]] - v[t1[0]])
            n_new2 = np.cross(v[t2[1]] - v[t2[0]], v[t2[2]] - v[t2[0]])
            len1 = float(np.linalg.norm(n_new1))
            len2 = float(np.linalg.norm(n_new2))
            if len1 < 1e-14 or len2 < 1e-14:
                continue
            if float(np.dot(n_new1 / len1, n_ref)) <= 0.1 or float(np.dot(n_new2 / len2, n_ref)) <= 0.1:
                continue

            old_max = max(float(asp[fi]), float(asp[fj]))
            new_max = max(_tri_asp(*t1), _tri_asp(*t2))
            if new_max < old_max * 0.9:
                f[fi] = t1
                f[fj] = t2
                used_faces.add(fi)
                used_faces.add(fj)
                existing_edges.add(new_key)
                flipped_any = True

        if not flipped_any:
            break

    return v.astype(np.float32), f


def _split_connected_components(
    verts: np.ndarray, faces: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a mesh into deterministic vertex-connected components via Union-Find."""
    n_verts = len(verts)
    parent = list(range(n_verts))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        _union(ia, ib)
        _union(ib, ic)

    comp_faces: dict[int, list[int]] = {}
    for fi, tri in enumerate(faces):
        comp_faces.setdefault(_find(int(tri[0])), []).append(fi)

    components: list[tuple[np.ndarray, np.ndarray]] = []
    for root in sorted(comp_faces):
        sub_f = faces[comp_faces[root]]
        uniq_v, inv = np.unique(sub_f, return_inverse=True)
        components.append(
            (verts[uniq_v].astype(np.float32), inv.reshape(-1, 3).astype(np.int32))
        )
    return components


def _mesh_surface_area(verts: np.ndarray, faces: np.ndarray) -> float:
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    return float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())


def _decimate_single_component(
    verts: np.ndarray,
    faces: np.ndarray,
    target_count: int,
    min_ret: float,
    max_edge_limit: float | None = None,
    enforce_watertight: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    orig_bdy, orig_nonman, orig_max_edge = _edge_topology_stats(verts, faces)
    is_orig_watertight = orig_bdy == 0 and orig_nonman == 0
    keep_watertight = enforce_watertight and is_orig_watertight
    edge_cap = (
        max_edge_limit
        if max_edge_limit is not None
        else (max(orig_max_edge * 2.2, 0.045) if keep_watertight else None)
    )

    if target_count >= len(faces):
        out_v, out_f = _flip_sliver_edges(verts, faces, aspect_limit=MAX_ASPECT_RATIO)
        if keep_watertight:
            nb, nm, me = _edge_topology_stats(out_v, out_f)
            if nb != 0 or nm != 0 or (edge_cap is not None and me > edge_cap):
                return verts, faces
        return out_v, out_f

    has_border = orig_bdy > 0
    cmin = verts.min(axis=0).astype(np.float64)
    cmax = verts.max(axis=0).astype(np.float64)
    cext = np.maximum(cmax - cmin, 1e-9)

    def _try_target(tgt: int) -> tuple[bool, tuple[np.ndarray, np.ndarray] | None, list]:
        local_cands = []
        if tgt >= len(faces):
            return True, (verts, faces), local_cands
        for agg in (5.0, 3.0, 7.0, 10.0):
            vo_raw, fo_raw = fast_simplification.simplify(
                verts,
                faces,
                target_count=max(4, tgt),
                agg=agg,
                preserve_border=has_border,
            )
            vo, fo = _clean_faces_and_compact(vo_raw, fo_raw)
            if len(vo) < 3 or len(fo) < 1:
                continue

            variants = [(False, vo, fo)]
            raw_ov = float(max((vo.max(axis=0) - cmax).max(), (cmin - vo.min(axis=0)).max()))
            if raw_ov > 0.00095:
                vc = np.clip(vo.astype(np.float64), cmin, cmax).astype(np.float32)
                vc, fc = _clean_faces_and_compact(vc, fo)
                if len(vc) >= 3 and len(fc) >= 1:
                    variants.append((True, vc, fc))

            for was_clipped, vv, ff in variants:
                vv_f, ff_f = _flip_sliver_edges(vv, ff, aspect_limit=MAX_ASPECT_RATIO)
                # Keep pre-flip if flipping broke watertightness or max_edge.
                if keep_watertight:
                    nb_f, nm_f, me_f = _edge_topology_stats(vv_f, ff_f)
                    if nb_f == 0 and nm_f == 0 and (edge_cap is None or me_f <= edge_cap):
                        vv, ff = vv_f, ff_f
                else:
                    vv, ff = vv_f, ff_f

                # Evaluate on 5-decimal quantized coordinates matching OBJ serialization.
                vv_q = np.round(vv.astype(np.float64), 5)
                asp, _ = _tri_aspect_ratios(vv_q, ff)
                sliver_frac = float((asp > SELECT_ASPECT_RATIO).mean())
                overshoot = float(max((vv_q.max(axis=0) - cmax).max(), (cmin - vv_q.min(axis=0)).max()))
                ret = float(((vv_q.max(axis=0) - vv_q.min(axis=0)) / cext).min())
                ok_ov = overshoot <= 0.00095
                ok_ret = ret >= min_ret
                ok_sliv = sliver_frac <= MAX_SLIVER_FRACTION

                ok_topo = True
                if keep_watertight:
                    nb, nm, me = _edge_topology_stats(vv_q, ff)
                    ok_topo = (
                        nb == 0
                        and nm == 0
                        and (edge_cap is None or me <= edge_cap)
                        and len(_split_connected_components(vv, ff)) == 1
                    )

                local_cands.append(
                    (
                        not ok_topo,
                        not ok_ov,
                        not ok_sliv,
                        not ok_ret,
                        was_clipped,
                        sliver_frac,
                        max(0.0, overshoot),
                        vv,
                        ff,
                    )
                )
                if ok_topo and ok_ov and ok_sliv and ok_ret and not was_clipped:
                    return True, (vv, ff), local_cands
        return False, None, local_cands

    if keep_watertight:
        # Ramp target_count deterministically upward until watertight + max_edge holds.
        n_orig = len(faces)
        ramp: list[int] = [target_count]
        cur = target_count
        while cur < n_orig:
            nxt = min(n_orig, max(cur + 12, int(round(cur * 1.15))))
            ramp.append(nxt)
            cur = nxt
        all_cands = []
        for tgt in ramp:
            ok, best, cands = _try_target(tgt)
            if ok and best is not None:
                return best
            good_topo = [c for c in cands if not c[0] and not c[1] and not c[2]]
            if good_topo:
                good_topo.sort(key=lambda x: (x[3], x[4], x[5], x[6]))
                return good_topo[0][7], good_topo[0][8]
            all_cands.extend(cands)
        if all_cands:
            all_cands.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5], x[6]))
            if not all_cands[0][0]:
                return all_cands[0][7], all_cands[0][8]
        return verts, faces

    ok, best, cands = _try_target(target_count)
    if ok and best is not None:
        return best
    if cands:
        cands.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5], x[6]))
        return cands[0][7], cands[0][8]
    return _flip_sliver_edges(verts, faces, aspect_limit=MAX_ASPECT_RATIO)


def _decimate_body_mesh(
    body_name: str,
    verts: np.ndarray,
    faces: np.ndarray,
    comps: list[tuple[np.ndarray, np.ndarray]],
    body_target: int,
    comp_struct_floor: int,
    comp_tiny_floor: int,
    comp_target_ret: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Decimate a body mesh, preserving every anatomical connected component."""
    if len(comps) == 1:
        return _decimate_single_component(verts, faces, body_target, comp_target_ret)

    n_comps = len(comps)
    orig_counts = [int(len(cf)) for _, cf in comps]
    areas = [max(1e-10, _mesh_surface_area(cv, cf)) for cv, cf in comps]
    floors = [
        min(nc, comp_tiny_floor if nc <= TINY_COMP_FACE_THRESHOLD else comp_struct_floor)
        for nc in orig_counts
    ]
    eff_budget = max(body_target, sum(floors))

    max_comp_tris = (
        int(round(eff_budget * MULTI_COMP_MAX_SHARE)) if n_comps >= 4 else eff_budget
    )
    caps = [min(nc, max(fl, max_comp_tris)) for nc, fl in zip(orig_counts, floors)]

    # Weight excess allocation by both surface area and topological triangle complexity
    # so complex branching bones (like the 1,450-tri sternum+costal-arch) are never starved.
    targets = list(floors)
    remaining = max(0, eff_budget - sum(targets))
    weights = [(a ** 0.7) * (nc ** 0.5) for a, nc in zip(areas, orig_counts)]
    for _ in range(8):
        if remaining <= 0:
            break
        free_idx = [i for i in range(n_comps) if targets[i] < caps[i]]
        if not free_idx:
            break
        wsum = sum(weights[i] for i in free_idx) or 1.0
        used = 0
        for i in free_idx:
            add = int(round(remaining * weights[i] / wsum))
            room = caps[i] - targets[i]
            give = min(room, max(0, add))
            targets[i] += give
            used += give
        if used == 0:
            for i in sorted(free_idx, key=lambda idx: (-weights[idx], idx)):
                if remaining <= 0:
                    break
                targets[i] += 1
                remaining -= 1
            break
        remaining = max(0, eff_budget - sum(targets))

    is_torso = body_name == "torso"
    edge_limit = TORSO_MAX_EDGE_M if is_torso else None
    out_vs: list[np.ndarray] = []
    out_fs: list[np.ndarray] = []
    offset = 0
    for (cv, cf), tc in zip(comps, targets):
        dvo, dfo = _decimate_single_component(
            cv,
            cf,
            tc,
            comp_target_ret,
            max_edge_limit=edge_limit,
            enforce_watertight=is_torso,
        )
        out_vs.append(dvo)
        out_fs.append(dfo + offset)
        offset += len(dvo)

    return np.vstack(out_vs).astype(np.float32), np.vstack(out_fs).astype(np.int32)


def _allocate_lod_targets(
    merged: dict[str, tuple[np.ndarray, np.ndarray]],
    comps_by_body: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    target_total: int,
    small_floor: int,
    large_floor: int,
    comp_struct_floor: int,
    comp_tiny_floor: int,
    torso_floor: int,
) -> dict[str, int]:
    orig = {b: int(len(faces)) for b, (_, faces) in merged.items()}
    floors: dict[str, int] = {}
    for b in merged:
        comps = comps_by_body[b]
        mc_floor = (
            sum(
                min(
                    len(cf),
                    comp_tiny_floor if len(cf) <= TINY_COMP_FACE_THRESHOLD else comp_struct_floor,
                )
                for _, cf in comps
            )
            if len(comps) > 1
            else 0
        )
        base_floor = min(orig[b], small_floor if _is_small_bone(b) else large_floor)
        if b == "torso":
            base_floor = max(base_floor, torso_floor)
        floors[b] = min(orig[b], max(base_floor, mc_floor))

    remaining = max(0, target_total - sum(floors.values()))
    weights = {b: max(0.0, float(orig[b] - floors[b]) ** 0.75) for b in merged}
    weight_sum = sum(weights.values()) or 1.0
    targets: dict[str, int] = {}
    for b in sorted(merged):
        target = floors[b] + int(round(remaining * weights[b] / weight_sum))
        targets[b] = max(floors[b], min(orig[b], target))
    return targets


def _encode_obj(body_name: str, lod_name: str, verts: np.ndarray, faces: np.ndarray) -> str:
    lines = [f"# anthro-01 {body_name} {lod_name}\n"]
    for x, y, z in verts:
        lines.append(f"v {_fmt_obj_coord(x)} {_fmt_obj_coord(y)} {_fmt_obj_coord(z)}\n")
    for a, b, c in faces:
        lines.append(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n")
    return "".join(lines)


def build_visual_meshes(
    ref_model: mujoco.MjModel,
) -> tuple[
    dict[str, str],
    dict[str, dict[str, int]],
    dict[str, dict[str, list[float]]],
    dict[str, int],
    float,
    float,
]:
    """Build deterministic body-local LOD0/LOD1/LOD2 OBJ files for all visual bodies."""
    merged_raw, z_min, z_max = _extract_body_local_meshes(ref_model)

    orig_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    orig_aabb_manifest: dict[str, dict[str, list[float]]] = {}
    orig_extents: dict[str, np.ndarray] = {}
    cleaned: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    comps_by_body: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    for bname in sorted(merged_raw):
        rv, rf = merged_raw[bname]
        omin = rv.min(axis=0).astype(np.float64)
        omax = rv.max(axis=0).astype(np.float64)
        orig_bounds[bname] = (omin, omax)
        orig_extents[bname] = omax - omin
        orig_aabb_manifest[bname] = {
            "max": _round_vec(omax, 6),
            "min": _round_vec(omin, 6),
        }

        vw, fw = _weld_and_clean_mesh(rv, rf, digits_vertex=WELD_DIGITS_VERTEX)
        comps = _split_connected_components(vw, fw)
        comps = _strip_non_watertight_emblem_scraps(bname, comps)
        vs: list[np.ndarray] = []
        fs: list[np.ndarray] = []
        offset = 0
        for cv, cf in comps:
            vs.append(cv)
            fs.append(cf + offset)
            offset += len(cv)
        cleaned[bname] = (np.vstack(vs).astype(np.float32), np.vstack(fs).astype(np.int32))
        comps_by_body[bname] = comps

    obj_files: dict[str, str] = {}
    body_lod_tris: dict[str, dict[str, int]] = {b: {} for b in cleaned}
    lod_totals: dict[str, int] = {}

    for (
        lod_name,
        target_total,
        small_floor,
        large_floor,
        hard_min_small,
        comp_struct_floor,
        comp_tiny_floor,
        min_aabb_retention,
        comp_target_ret,
        torso_floor,
    ) in LOD_CONFIGS:
        targets = _allocate_lod_targets(
            cleaned,
            comps_by_body,
            target_total,
            small_floor,
            large_floor,
            comp_struct_floor,
            comp_tiny_floor,
            torso_floor,
        )
        lod_tris = 0
        for bname in sorted(cleaned):
            verts, faces = cleaned[bname]
            orig_faces = int(len(faces))
            comps = comps_by_body[bname]
            vo, fo = _decimate_body_mesh(
                bname,
                verts,
                faces,
                comps,
                targets[bname],
                comp_struct_floor,
                comp_tiny_floor,
                comp_target_ret,
            )

            # Flip shared obtuse diagonals on non-torso bodies (torso components are
            # already sliver-checked under watertight + max-edge guards inside _decimate_body_mesh).
            if bname != "torso":
                vo, fo = _flip_sliver_edges(vo, fo, aspect_limit=MAX_ASPECT_RATIO)

            if len(vo) < 3 or len(fo) < 1:
                raise AssertionError(f"Degenerate decimated mesh for {bname} {lod_name}")
            if not np.all(np.isfinite(vo)):
                raise AssertionError(f"Non-finite vertex in {bname} {lod_name}")
            if int(fo.min()) < 0 or int(fo.max()) >= len(vo):
                raise AssertionError(f"Out-of-range face index in {bname} {lod_name}")
            if _is_small_bone(bname):
                req_min = min(orig_faces, hard_min_small)
                if len(fo) < req_min:
                    raise AssertionError(
                        f"Small bone {bname} {lod_name} collapsed to {len(fo)} < {req_min} tris"
                    )

            # Enforce zero degenerate triangles and <= 1% high-aspect (> 40.0) triangles
            # on the exact 5-decimal quantized coordinates serialized to OBJ.
            vo_q = np.round(vo.astype(np.float64), 5)
            aspects, areas = _tri_aspect_ratios(vo_q, fo)
            n_degen = int((areas <= MIN_TRI_AREA).sum())
            if n_degen > 0:
                raise AssertionError(f"Degenerate triangles on {bname} {lod_name}: {n_degen}")
            sliver_frac = float((aspects > MAX_ASPECT_RATIO).mean())
            if sliver_frac > MAX_SLIVER_FRACTION:
                raise AssertionError(
                    f"High-aspect sliver fraction on {bname} {lod_name}: "
                    f"{100.0 * sliver_frac:.2f}% > {100.0 * MAX_SLIVER_FRACTION:.2f}% "
                    f"(max_aspect={float(aspects.max()):.1f})"
                )

            # Enforce original AABB containment within 2.0 mm on every axis.
            omin, omax = orig_bounds[bname]
            overshoot = float(
                max(
                    (vo_q.max(axis=0) - omax).max(),
                    (omin - vo_q.min(axis=0)).max(),
                )
            )
            if overshoot > MAX_AABB_OVERSHOOT_M:
                raise AssertionError(
                    f"AABB overshoot on {bname} {lod_name}: "
                    f"{overshoot * 1000.0:.3f} mm > {MAX_AABB_OVERSHOOT_M * 1000.0:.1f} mm"
                )

            # Enforce per-axis AABB-extent retention against the original mesh.
            new_ext = vo_q.max(axis=0) - vo_q.min(axis=0)
            ratios = new_ext / np.maximum(orig_extents[bname], 1e-9)
            min_ratio = float(ratios.min())
            if min_ratio < min_aabb_retention:
                raise AssertionError(
                    f"AABB extent collapse on {bname} {lod_name}: "
                    f"min_ratio={min_ratio:.4f} < {min_aabb_retention:.2f} "
                    f"(orig={orig_extents[bname].tolist()}, new={new_ext.tolist()})"
                )

            # Verify connected-component retention and watertightness on torso.
            if len(comps) > 1:
                out_comps = _split_connected_components(vo, fo)
                if bname == "torso":
                    if len(out_comps) != 37:
                        raise AssertionError(
                            f"torso {lod_name} expected exactly 37 anatomical components, got {len(out_comps)}"
                        )
                    nb, nm, me = _edge_topology_stats(vo_q, fo)
                    if nb != 0 or nm != 0:
                        raise AssertionError(
                            f"torso {lod_name} topology torn: bdy={nb}, nonman={nm}"
                        )
                    if me > TORSO_MAX_EDGE_M:
                        raise AssertionError(
                            f"torso {lod_name} bridging shard detected: max_edge={me * 1000.0:.2f} mm > {TORSO_MAX_EDGE_M * 1000.0:.1f} mm"
                        )
                    sternum_tris = max(len(cf) for _, cf in out_comps)
                    req_st = TORSO_MIN_STERNUM_TRIS[lod_name]
                    if sternum_tris < req_st:
                        raise AssertionError(
                            f"torso {lod_name} sternum+costal arch starved: {sternum_tris} < {req_st} tris"
                        )
                elif len(out_comps) < len(comps):
                    raise AssertionError(
                        f"Component loss on {bname} {lod_name}: "
                        f"{len(out_comps)} < {len(comps)} connected components"
                    )

            # Validate mesh geometry with trimesh.
            tm = trimesh.Trimesh(vertices=vo, faces=fo, process=False)
            if not np.all(np.isfinite(tm.bounds)):
                raise AssertionError(f"Invalid trimesh bounds for {bname} {lod_name}")

            rel_path = f"meshes/{bname}_{lod_name}.obj"
            obj_text = _encode_obj(bname, lod_name, vo, fo)
            _assert_clean_ascii_and_no_host_paths(obj_text, rel_path)
            obj_files[rel_path] = obj_text
            body_lod_tris[bname][lod_name] = int(len(fo))
            lod_tris += int(len(fo))
        lod_totals[lod_name] = lod_tris

    return obj_files, body_lod_tris, orig_aabb_manifest, lod_totals, z_min, z_max


def _load_myosim_standing_posture(model: mujoco.MjModel) -> dict[str, object]:
    postures_path = Path(myo_sim.__file__).resolve().parent / "build" / "data" / "postures.json"
    raw = json.loads(postures_path.read_text(encoding="utf-8"))
    standing = raw["models"]["myofullbody"]["standing"]
    valid_joints = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(model.njnt)
    }
    filtered_joints = {
        k: _round_float(v, 8)
        for k, v in sorted(standing["joints"].items())
        if k in valid_joints
    }
    return {
        "source": "myo_sim/build/data/postures.json#models.myofullbody.standing",
        "root_z": _round_float(standing["root_z"], 8),
        "joints": filtered_joints,
    }


def _build_hand_postures(model: mujoco.MjModel, standing_posture: dict[str, object]) -> dict[str, dict[str, float]]:
    """Build verified bilateral hand postures plus filtered upstream standing posture."""
    # Exact joint-name mapping in myofullbody (noting upstream right-hand quirks:
    # cmc_flexion, cmc_abduction, md3_flexion, pm4_flexion omit the _r suffix).
    def _bilateral(r_pose: dict[str, float]) -> dict[str, float]:
        full: dict[str, float] = {}
        for jname, val in r_pose.items():
            full[jname] = val
            if jname.endswith("_r"):
                lname = jname[:-2] + "_l"
            else:
                lname = jname + "_l"
            full[lname] = val
        return full

    open_r = {
        "deviation_r": 0.0,
        "flexion_r": 0.0,
        "cmc_flexion": 0.0,
        "cmc_abduction": 0.0,
        "mp_flexion_r": 0.0,
        "ip_flexion_r": 0.0,
        "mcp2_flexion_r": 0.0,
        "mcp2_abduction_r": 0.0,
        "pm2_flexion_r": 0.0,
        "md2_flexion_r": 0.0,
        "mcp3_flexion_r": 0.0,
        "mcp3_abduction_r": 0.0,
        "pm3_flexion_r": 0.0,
        "md3_flexion": 0.0,
        "mcp4_flexion_r": 0.0,
        "mcp4_abduction_r": 0.0,
        "pm4_flexion": 0.0,
        "md4_flexion_r": 0.0,
        "mcp5_flexion_r": 0.0,
        "mcp5_abduction_r": 0.0,
        "pm5_flexion_r": 0.0,
        "md5_flexion_r": 0.0,
    }

    power_grasp_r = {
        **open_r,
        "cmc_flexion": -0.55,
        "cmc_abduction": -0.30,
        "mp_flexion_r": -0.50,
        "ip_flexion_r": -0.75,
        "mcp2_flexion_r": 1.15,
        "pm2_flexion_r": 1.25,
        "md2_flexion_r": 0.85,
        "mcp3_flexion_r": 1.20,
        "pm3_flexion_r": 1.30,
        "md3_flexion": 0.85,
        "mcp4_flexion_r": 1.20,
        "pm4_flexion": 1.30,
        "md4_flexion_r": 0.85,
        "mcp5_flexion_r": 1.15,
        "pm5_flexion_r": 1.25,
        "md5_flexion_r": 0.80,
    }

    pinch_r = {
        **open_r,
        "cmc_flexion": -0.35,
        "cmc_abduction": -0.45,
        "mp_flexion_r": -0.35,
        "ip_flexion_r": -0.55,
        "mcp2_flexion_r": 0.95,
        "pm2_flexion_r": 0.95,
        "md2_flexion_r": 0.50,
        "mcp3_flexion_r": 0.35,
        "pm3_flexion_r": 0.40,
        "md3_flexion": 0.25,
        "mcp4_flexion_r": 0.40,
        "pm4_flexion": 0.45,
        "md4_flexion_r": 0.25,
        "mcp5_flexion_r": 0.45,
        "pm5_flexion_r": 0.50,
        "md5_flexion_r": 0.30,
    }

    point_r = {
        **open_r,
        "cmc_flexion": -0.45,
        "cmc_abduction": -0.25,
        "mp_flexion_r": -0.40,
        "ip_flexion_r": -0.50,
        "mcp3_flexion_r": 1.20,
        "pm3_flexion_r": 1.30,
        "md3_flexion": 0.85,
        "mcp4_flexion_r": 1.20,
        "pm4_flexion": 1.30,
        "md4_flexion_r": 0.85,
        "mcp5_flexion_r": 1.15,
        "pm5_flexion_r": 1.25,
        "md5_flexion_r": 0.80,
    }

    postures = {
        "open": _bilateral(open_r),
        "pinch": _bilateral(pinch_r),
        "point": _bilateral(point_r),
        "power_grasp": _bilateral(power_grasp_r),
        "standing_myosim": dict(standing_posture["joints"]),
    }

    # Verify every joint exists in myofullbody and lies strictly within jnt_range.
    validated: dict[str, dict[str, float]] = {}
    for pname in sorted(postures):
        pose_out: dict[str, float] = {}
        for jname in sorted(postures[pname]):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise KeyError(f"Posture {pname!r} references unknown joint {jname!r}")
            val = _round_float(postures[pname][jname], 8)
            if model.jnt_limited[jid]:
                lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
                if not (lo - 1e-6 <= val <= hi + 1e-6):
                    raise ValueError(
                        f"Posture {pname!r} joint {jname!r}={val} out of range [{lo}, {hi}]"
                    )
            pose_out[jname] = val
        validated[pname] = pose_out
    return validated


def _generate_golden_fk(
    model: mujoco.MjModel,
    standing_posture: dict[str, object],
) -> list[dict[str, object]]:
    """Generate 10 deterministic golden FK samples verified through mj_fwdPosition."""
    data = mujoco.MjData(model)
    couplings = JointCouplings.from_model(model)
    dep_qpos = set(couplings.dep_qpos.tolist()) | set(couplings.locked_qpos.tolist())

    sample_site_ids = []
    for sname in GOLDEN_SAMPLE_SITES:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
        if sid < 0:
            raise KeyError(f"Golden sample site not found in model: {sname!r}")
        sample_site_ids.append((sname, sid))

    def _record(name: str, qpos: np.ndarray) -> dict[str, object]:
        # Round qpos first, re-project couplings for exact consistency, then evaluate FK
        # on the exact qpos values stored in rig-manifest.json so downstream tests match <1e-6!
        q_clean = np.array([_round_float(v, 8) for v in qpos], dtype=np.float64)
        # Re-normalize free-joint quaternion to unit length after rounding.
        q_norm = float(np.linalg.norm(q_clean[3:7]))
        q_clean[3:7] = q_clean[3:7] / q_norm
        q_clean[3:7] = np.array([_round_float(v, 8) for v in q_clean[3:7]], dtype=np.float64)
        project_joint_couplings(couplings, q_clean)
        q_clean = np.array([_round_float(v, 8) for v in q_clean], dtype=np.float64)

        data.qpos[:] = q_clean
        mujoco.mj_fwdPosition(model, data)

        return {
            "name": name,
            "qpos": [_round_float(v, 8) for v in q_clean],
            "body_xpos": [_round_vec(data.xpos[b], 8) for b in range(model.nbody)],
            "body_xquat": [_round_vec(data.xquat[b], 8) for b in range(model.nbody)],
            "sample_sites": {
                sname: _round_vec(data.site_xpos[sid], 8)
                for sname, sid in sample_site_ids
            },
        }

    samples: list[dict[str, object]] = []

    # 1. Canonical zero pose (qpos0).
    samples.append(_record("zero", model.qpos0.copy()))

    # 2. Upstream standing posture from postures.json.
    q_stand = model.qpos0.copy()
    q_stand[2] = float(standing_posture["root_z"])
    for jname, val in standing_posture["joints"].items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            q_stand[int(model.jnt_qposadr[jid])] = float(val)
    project_joint_couplings(couplings, q_stand)
    samples.append(_record("standing", q_stand))

    # 3..10. Eight deterministic seeded random whole-body + 5-finger poses.
    rng = np.random.default_rng(GOLDEN_RANDOM_SEED)
    for idx in range(1, NUM_RANDOM_GOLDEN_POSES + 1):
        q = model.qpos0.copy()
        q[0] += float(rng.uniform(-0.18, 0.18))
        q[1] += float(rng.uniform(-0.18, 0.18))
        q[2] += float(rng.uniform(-0.08, 0.08))
        q[3:7] = _axis_angle_quat(rng.normal(size=3), float(rng.uniform(-0.22, 0.22)))
        for j in range(model.njnt):
            jtype = int(model.jnt_type[j])
            if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            qadr = int(model.jnt_qposadr[j])
            if qadr in dep_qpos:
                continue
            lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
            if not model.jnt_limited[j] or hi <= lo:
                lo, hi = -0.3, 0.3
            q[qadr] = float(rng.uniform(lo * 0.7, hi * 0.7))
        project_joint_couplings(couplings, q)
        samples.append(_record(f"random_{idx:02d}", q))

    return samples


def build_rig_manifest(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    body_lod_tris: dict[str, dict[str, int]],
    orig_aabb_manifest: dict[str, dict[str, list[float]]],
    z_min: float,
    z_max: float,
) -> dict[str, object]:
    """Assemble the complete rig-manifest.json payload."""
    data0 = mujoco.MjData(model)
    mujoco.mj_forward(model, data0)

    spec_jnt_ref = {j.name: float(j.ref) for j in spec.joints}

    bodies = []
    for b in range(model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
        pid = int(model.body_parentid[b])
        parent_name = None if b == 0 else mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, pid)
        mesh_refs = []
        if bname in body_lod_tris:
            mesh_refs.append(
                {
                    "lod0": f"meshes/{bname}_lod0.obj",
                    "lod1": f"meshes/{bname}_lod1.obj",
                    "lod2": f"meshes/{bname}_lod2.obj",
                    "lod_tris": dict(body_lod_tris[bname]),
                    "orig_aabb": dict(orig_aabb_manifest[bname]),
                    "pos": [0.0, 0.0, 0.0],
                    "quat": [1.0, 0.0, 0.0, 0.0],
                }
            )
        bodies.append(
            {
                "diaginertia": _round_vec(model.body_inertia[b], 8),
                "id": b,
                "ipos": _round_vec(model.body_ipos[b], 8),
                "iquat": _round_vec(model.body_iquat[b], 8),
                "mass": _round_float(model.body_mass[b], 8),
                "material_class": _material_class_for_body(bname),
                "mesh_refs": mesh_refs,
                "name": bname,
                "parent": parent_name,
                "parent_id": -1 if b == 0 else pid,
                "pos": _round_vec(model.body_pos[b], 8),
                "quat": _round_vec(model.body_quat[b], 8),
            }
        )

    joints = []
    for j in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        jtype = int(model.jnt_type[j])
        qadr = int(model.jnt_qposadr[j])
        dadr = int(model.jnt_dofadr[j])
        bid = int(model.jnt_bodyid[j])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            qpos0_val: object = _round_vec(model.qpos0[qadr : qadr + 7], 8)
            ref_val: object = None
        else:
            qpos0_val = _round_float(model.qpos0[qadr], 8)
            ref_val = _round_float(spec_jnt_ref.get(jname, 0.0), 8)
        joints.append(
            {
                "axis": _round_vec(model.jnt_axis[j], 8),
                "body": bname,
                "body_id": bid,
                "dofadr": dadr,
                "id": j,
                "limited": bool(model.jnt_limited[j]),
                "name": jname,
                "pos": _round_vec(model.jnt_pos[j], 8),
                "qpos0": qpos0_val,
                "qposadr": qadr,
                "range": _round_vec(model.jnt_range[j], 8),
                "ref": ref_val,
                "type": JOINT_TYPE_NAMES[jtype],
            }
        )

    equality_couplings = []
    for e in range(model.neq):
        if int(model.eq_type[e]) != int(mujoco.mjtEq.mjEQ_JOINT):
            raise ValueError(f"Unexpected non-joint equality type at index {e}: {int(model.eq_type[e])}")
        ename = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or f"eq_{e}"
        j1 = int(model.eq_obj1id[e])
        j2 = int(model.eq_obj2id[e])
        driven_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j1)
        driver_name = None if j2 < 0 else mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j2)
        q1 = int(model.jnt_qposadr[j1])
        q2 = None if j2 < 0 else int(model.jnt_qposadr[j2])
        equality_couplings.append(
            {
                "active": bool(model.eq_active0[e]),
                "driven_joint": driven_name,
                "driven_qpos0": _round_float(model.qpos0[q1], 8),
                "driven_qposadr": q1,
                "driver_joint": driver_name,
                "driver_qpos0": None if q2 is None else _round_float(model.qpos0[q2], 8),
                "driver_qposadr": q2,
                "id": e,
                "name": ename,
                "polycoef": _round_vec(model.eq_data[e, :5], 8),
            }
        )

    sites = []
    for s in range(model.nsite):
        sname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s)
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.site_bodyid[s]))
        sites.append(
            {
                "body": bname,
                "id": s,
                "name": sname,
                "pos": _round_vec(model.site_pos[s], 7),
            }
        )

    tendon_to_act_range: dict[int, list[float]] = {}
    for a in range(model.nu):
        if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_TENDON):
            tid = int(model.actuator_trnid[a, 0])
            tendon_to_act_range[tid] = _round_vec(model.actuator_lengthrange[a], 7)

    tendons = []
    for t in range(model.ntendon):
        tname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, t)
        adr = int(model.tendon_adr[t])
        num = int(model.tendon_num[t])
        t_sites: list[str] = []
        t_wraps: list[str] = []
        for w in range(adr, adr + num):
            wtype = int(model.wrap_type[w])
            wid = int(model.wrap_objid[w])
            if wtype == int(mujoco.mjtWrap.mjWRAP_SITE):
                t_sites.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, wid))
            elif wtype in (
                int(mujoco.mjtWrap.mjWRAP_SPHERE),
                int(mujoco.mjtWrap.mjWRAP_CYLINDER),
            ):
                t_wraps.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, wid))
        tendons.append(
            {
                "id": t,
                "length0": _round_float(data0.ten_length[t], 7),
                "lengthrange": tendon_to_act_range.get(t, _round_vec(model.tendon_range[t], 7)),
                "name": tname,
                "sites": t_sites,
                "wrap_geoms": t_wraps,
            }
        )

    muscles = []
    muscle_groups_map: dict[str, list[str]] = {}
    for a in range(model.nu):
        aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        tid = int(model.actuator_trnid[a, 0])
        tname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, tid)
        group = _muscle_group_for_actuator(aname)
        muscle_groups_map.setdefault(group, []).append(aname)
        muscles.append(
            {
                "biasprm": _round_vec(model.actuator_biasprm[a], 7),
                "gainprm": _round_vec(model.actuator_gainprm[a], 7),
                "group": group,
                "id": a,
                "lengthrange": _round_vec(model.actuator_lengthrange[a], 7),
                "max_force": _round_float(model.actuator_gainprm[a, 2], 6),
                "name": aname,
                "tendon": tname,
            }
        )
    muscle_groups = {g: sorted(names) for g, names in sorted(muscle_groups_map.items())}

    standing_posture = _load_myosim_standing_posture(model)
    hand_postures = _build_hand_postures(model, standing_posture)
    golden_fk = _generate_golden_fk(model, standing_posture)

    return {
        "bodies": bodies,
        "equality_couplings": equality_couplings,
        "generator": "tools/anthro/build_anthro_model.py",
        "golden_fk": golden_fk,
        "hand_postures": hand_postures,
        "joints": joints,
        "model_summary": {
            "nbody": int(model.nbody),
            "neq": int(model.neq),
            "njnt": int(model.njnt),
            "nq": int(model.nq),
            "nsensor": int(model.nsensor),
            "nsite": int(model.nsite),
            "ntendon": int(model.ntendon),
            "nu": int(model.nu),
            "nv": int(model.nv),
            "nwrap": int(model.nwrap),
            "standing_height_m": _round_float(z_max - z_min, 6),
            "standing_min_z_m": _round_float(z_min, 6),
            "total_mass_kg": _round_float(float(model.body_mass.sum()), 6),
            "visual_mesh_bodies": len(body_lod_tris),
        },
        "muscle_groups": muscle_groups,
        "muscles": muscles,
        "schema": RIG_SCHEMA,
        "sites": sites,
        "source": {
            "license": "Apache-2.0",
            "model": "myofullbody",
            "mujoco_version": mujoco.__version__,
            "package": "myo-sim==0.2.5",
        },
        "standing_posture": standing_posture,
        "tendons": tendons,
    }


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def emit_all(out_dir: Path) -> dict[str, object]:
    """Build and write all deterministic Anthro-01 model assets into out_dir."""
    with _redirect_mujoco_warnings():
        spec, ref_model = _compile_reference_model()
        physics_xml, compiled_model = build_physics_xml(spec, ref_model)
        obj_files, body_lod_tris, orig_aabb_manifest, lod_totals, z_min, z_max = build_visual_meshes(
            ref_model
        )
        rig_manifest = build_rig_manifest(
            spec, compiled_model, body_lod_tris, orig_aabb_manifest, z_min, z_max
        )

    rig_json = json.dumps(
        rig_manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ) + "\n"
    _assert_clean_ascii_and_no_host_paths(rig_json, "rig-manifest.json")

    emitted_texts: dict[str, str] = {
        "anthro01_physics.xml": physics_xml,
        "rig-manifest.json": rig_json,
        **obj_files,
    }

    # Remove stale files under out_dir/meshes if regenerating into an existing directory.
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = out_dir / "meshes"
    if meshes_dir.exists():
        expected_mesh_names = {Path(rel).name for rel in obj_files}
        for existing in list(meshes_dir.iterdir()):
            if existing.is_file() and existing.name not in expected_mesh_names:
                existing.unlink()

    file_records: list[dict[str, object]] = []
    listed_bytes = 0
    for rel_path in sorted(emitted_texts):
        payload = emitted_texts[rel_path].encode("ascii")
        target = out_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        listed_bytes += len(payload)
        file_records.append(
            {
                "bytes": len(payload),
                "path": rel_path,
                "sha256": _sha256_bytes(payload),
            }
        )

    build_manifest = {
        "budget_bytes": TOTAL_BUDGET_BYTES,
        "files": file_records,
        "generator": "tools/anthro/build_anthro_model.py",
        "lod_total_tris": lod_totals,
        "physics_xml_budget_bytes": PHYSICS_XML_BUDGET_BYTES,
        "schema": BUILD_MANIFEST_SCHEMA,
        "source": {
            "license": "Apache-2.0",
            "model": "myofullbody",
            "mujoco_version": mujoco.__version__,
            "package": "myo-sim==0.2.5",
        },
        "total_bytes": listed_bytes,
    }
    build_json = json.dumps(
        build_manifest,
        sort_keys=True,
        indent=2,
        ensure_ascii=True,
        allow_nan=False,
    ) + "\n"
    _assert_clean_ascii_and_no_host_paths(build_json, "build-manifest.json")

    build_manifest_bytes = build_json.encode("ascii")
    (out_dir / "build-manifest.json").write_bytes(build_manifest_bytes)

    total_dir_bytes = listed_bytes + len(build_manifest_bytes)
    if total_dir_bytes > TOTAL_BUDGET_BYTES:
        raise ValueError(
            f"Total model directory size exceeds 4.0 MiB budget: "
            f"{total_dir_bytes} > {TOTAL_BUDGET_BYTES}"
        )

    return {
        "build_manifest_bytes": len(build_manifest_bytes),
        "file_count": len(file_records) + 1,
        "listed_bytes": listed_bytes,
        "lod_total_tris": lod_totals,
        "physics_xml_bytes": len(physics_xml.encode("ascii")),
        "rig_manifest_bytes": len(rig_json.encode("ascii")),
        "total_dir_bytes": total_dir_bytes,
    }


def _collect_files(directory: Path) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    if not directory.exists():
        return result
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            rel = path.relative_to(directory).as_posix()
            result[rel] = path.read_bytes()
    return result


def check_determinism(out_dir: Path) -> int:
    """Rebuild into a temp dir and verify 100% byte-for-byte identity with out_dir."""
    if not out_dir.is_dir():
        print(f"FAIL: target model directory does not exist: {out_dir}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="anthro01_check_") as tmp:
        tmp_dir = Path(tmp)
        summary = emit_all(tmp_dir)
        actual = _collect_files(out_dir)
        expected = _collect_files(tmp_dir)

    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    differing = sorted(
        rel for rel in (set(expected) & set(actual)) if expected[rel] != actual[rel]
    )

    if missing or extra or differing:
        print("FAIL: determinism check detected mismatches:", file=sys.stderr)
        for rel in missing:
            print(f"  MISSING: {rel}", file=sys.stderr)
        for rel in extra:
            print(f"  EXTRA:   {rel}", file=sys.stderr)
        for rel in differing:
            print(
                f"  DIFF:    {rel} (actual={len(actual[rel])}B, expected={len(expected[rel])}B)",
                file=sys.stderr,
            )
        return 1

    print(
        json.dumps(
            {
                "status": "pass",
                "verified_files": len(actual),
                "total_dir_bytes": summary["total_dir_bytes"],
                "budget_bytes": TOTAL_BUDGET_BYTES,
                "lod_total_tris": summary["lod_total_tris"],
            },
            sort_keys=True,
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_emit = sub.add_parser("emit", help="Emit deterministic Anthro-01 model assets.")
    p_emit.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination model directory (default: robots/anthro-01/model)",
    )

    p_check = sub.add_parser(
        "check",
        help="Rebuild in a temp directory and assert byte-for-byte match.",
    )
    p_check.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Checked-in model directory to verify (default: robots/anthro-01/model)",
    )

    args = parser.parse_args(argv)
    if args.command == "emit":
        summary = emit_all(args.out_dir)
        print(json.dumps({"status": "emitted", **summary}, sort_keys=True, indent=2))
        return 0
    if args.command == "check":
        return check_determinism(args.out_dir)
    return 2


if __name__ == "__main__":
    sys.exit(main())
