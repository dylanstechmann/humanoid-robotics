"""Unit tests for the Anthro-01 anatomical endoskeleton profile and model assets.

Core tests use the Python standard library only so ``PYTHONPATH=src python3 -m
unittest discover -s tests`` runs without third-party dependencies. MuJoCo 4.1.0
simulation checks execute automatically whenever ``mujoco`` is importable.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import sys
import unittest
import xml.etree.ElementTree as ET

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from humanoid_robotics.strict_json import load_strict

try:
    import mujoco  # type: ignore[import-not-found]
    HAS_MUJOCO = True
except ImportError:
    mujoco = None
    HAS_MUJOCO = False

REPO_ROOT = Path(__file__).resolve().parent.parent
ANTHRO_DIR = REPO_ROOT / "robots" / "anthro-01"
MODEL_DIR = ANTHRO_DIR / "model"
PROFILE_PATH = ANTHRO_DIR / "profile.json"
README_PATH = ANTHRO_DIR / "README.md"
PHYSICS_XML_PATH = MODEL_DIR / "anthro01_physics.xml"
RIG_MANIFEST_PATH = MODEL_DIR / "rig-manifest.json"
BUILD_MANIFEST_PATH = MODEL_DIR / "build-manifest.json"
NOTICE_PATH = REPO_ROOT / "NOTICE"
LICENSE_PATH = REPO_ROOT / "LICENSES" / "Apache-2.0-myosim.txt"
BUILDER_PATH = REPO_ROOT / "tools" / "anthro" / "build_anthro_model.py"

TOTAL_BUDGET_BYTES = 4 * 1024 * 1024
PHYSICS_XML_BUDGET_BYTES = 3 * 1024 * 1024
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


class _TestJsonError(ValueError):
    pass


def _quat_mul(q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _quat_norm(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    mag = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if mag < 1e-15:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / mag, q[1] / mag, q[2] / mag, q[3] / mag)


def _quat_rot(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    w, qx, qy, qz = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    cx = qy * tz - qz * ty
    cy = qz * tx - qx * tz
    cz = qx * ty - qy * tx
    return (vx + w * tx + cx, vy + w * ty + cy, vz + w * tz + cz)


def _axis_angle_quat(axis: tuple[float, float, float], angle: float) -> tuple[float, float, float, float]:
    ax, ay, az = axis
    mag = math.sqrt(ax * ax + ay * ay + az * az)
    if mag < 1e-15:
        return (1.0, 0.0, 0.0, 0.0)
    half = 0.5 * angle
    s = math.sin(half) / mag
    return (math.cos(half), ax * s, ay * s, az * s)


def _vec_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_scale(v: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (v[0] * s, v[1] * s, v[2] * s)


def _quat_angle_error(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> float:
    dot = q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]
    sign = -1.0 if dot < 0.0 else 1.0
    diff_norm = math.sqrt(
        (q1[0] - sign * q2[0]) ** 2
        + (q1[1] - sign * q2[1]) ** 2
        + (q1[2] - sign * q2[2]) ** 2
        + (q1[3] - sign * q2[3]) ** 2
    )
    return 2.0 * math.asin(min(1.0, 0.5 * diff_norm))


def _load_obj_verts_faces(path: Path) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("v "):
            parts = line.split()
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("f "):
            parts = line.split()
            faces.append((int(parts[1]) - 1, int(parts[2]) - 1, int(parts[3]) - 1))
    return verts, faces


def _obj_bounds(
    verts: list[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _obj_extents(verts: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    lo, hi = _obj_bounds(verts)
    return (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])


def _obj_triangle_quality(
    verts: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    aspect_limit: float = 40.0,
) -> tuple[int, int, float]:
    """Return (n_degenerate, n_high_aspect, max_aspect) for an OBJ mesh."""
    n_degen = 0
    n_sliver = 0
    max_aspect = 0.0
    for a, b, c in faces:
        ax, ay, az = verts[a]
        bx, by, bz = verts[b]
        cx, cy, cz = verts[c]
        abx, aby, abz = bx - ax, by - ay, bz - az
        bcx, bcy, bcz = cx - bx, cy - by, cz - bz
        cax, cay, caz = ax - cx, ay - cy, az - cz
        l0 = math.sqrt(abx * abx + aby * aby + abz * abz)
        l1 = math.sqrt(bcx * bcx + bcy * bcy + bcz * bcz)
        l2 = math.sqrt(cax * cax + cay * cay + caz * caz)
        longest = max(l0, l1, l2)
        crx = aby * (cz - az) - abz * (cy - ay)
        cry = abz * (cx - ax) - abx * (cz - az)
        crz = abx * (cy - ay) - aby * (cx - ax)
        area = 0.5 * math.sqrt(crx * crx + cry * cry + crz * crz)
        if area <= 1e-14:
            n_degen += 1
            n_sliver += 1
            max_aspect = float("inf")
            continue
        aspect = (longest * longest) / (2.0 * area)
        if aspect > max_aspect:
            max_aspect = aspect
        if aspect > aspect_limit:
            n_sliver += 1
    return n_degen, n_sliver, max_aspect


def _obj_edge_topology(
    verts: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> tuple[int, int, float]:
    """Return (n_boundary_edges, n_nonmanifold_edges, max_edge_len_m)."""
    counts: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            counts[key] = counts.get(key, 0) + 1
    n_bdy = 0
    n_nonman = 0
    max_edge = 0.0
    for (u, w), cnt in counts.items():
        if cnt == 1:
            n_bdy += 1
        elif cnt > 2:
            n_nonman += 1
        ux, uy, uz = verts[u]
        wx, wy, wz = verts[w]
        dist = math.sqrt((wx - ux) ** 2 + (wy - uy) ** 2 + (wz - uz) ** 2)
        if dist > max_edge:
            max_edge = dist
    return n_bdy, n_nonman, max_edge


def _count_connected_components(n_verts: int, faces: list[tuple[int, int, int]]) -> int:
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
        _union(a, b)
        _union(b, c)
    return len({_find(a) for a, _, _ in faces})


def _max_component_faces(n_verts: int, faces: list[tuple[int, int, int]]) -> int:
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
        _union(a, b)
        _union(b, c)
    comp_sizes: dict[int, int] = {}
    for a, _, _ in faces:
        r = _find(a)
        comp_sizes[r] = comp_sizes.get(r, 0) + 1
    return max(comp_sizes.values()) if comp_sizes else 0


def _pure_python_fk(rig: dict, qpos: list[float]) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float, float]]]:
    """Pure-stdlib forward kinematics matching MuJoCo mj_fwdPosition."""
    bodies = rig["bodies"]
    joints_by_body: dict[int, list[dict]] = {}
    for joint in rig["joints"]:
        joints_by_body.setdefault(int(joint["body_id"]), []).append(joint)

    xpos: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(bodies)
    xquat: list[tuple[float, float, float, float]] = [(1.0, 0.0, 0.0, 0.0)] * len(bodies)

    for body in bodies:
        bid = int(body["id"])
        if bid == 0:
            continue
        pid = int(body["parent_id"])
        p_pos = xpos[pid]
        p_quat = xquat[pid]
        body_joints = joints_by_body.get(bid, [])

        if len(body_joints) == 1 and body_joints[0]["type"] == "free":
            qadr = int(body_joints[0]["qposadr"])
            xpos[bid] = (float(qpos[qadr]), float(qpos[qadr + 1]), float(qpos[qadr + 2]))
            xquat[bid] = _quat_norm(
                (float(qpos[qadr + 3]), float(qpos[qadr + 4]), float(qpos[qadr + 5]), float(qpos[qadr + 6]))
            )
            continue

        b_pos = tuple(float(x) for x in body["pos"])
        b_quat = _quat_norm(tuple(float(x) for x in body["quat"]))
        pos = _vec_add(p_pos, _quat_rot(p_quat, b_pos))
        quat = _quat_norm(_quat_mul(p_quat, b_quat))

        for joint in body_joints:
            jtype = joint["type"]
            qadr = int(joint["qposadr"])
            dq = float(qpos[qadr]) - float(joint["ref"])
            axis = tuple(float(x) for x in joint["axis"])
            if jtype == "slide":
                pos = _vec_add(pos, _vec_scale(_quat_rot(quat, axis), dq))
            elif jtype == "hinge":
                jpos = tuple(float(x) for x in joint["pos"])
                anchor = _vec_add(pos, _quat_rot(quat, jpos))
                quat = _quat_norm(_quat_mul(quat, _axis_angle_quat(axis, dq)))
                pos = _vec_sub(anchor, _quat_rot(quat, jpos))
            else:
                raise AssertionError(f"Unexpected joint type in FK: {jtype!r}")

        xpos[bid] = pos
        xquat[bid] = quat

    return xpos, xquat


class AnthroModelStdlibTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile, _ = load_strict(PROFILE_PATH, "profile", _TestJsonError)
        cls.build_manifest, _ = load_strict(BUILD_MANIFEST_PATH, "build-manifest", _TestJsonError)
        cls.rig, _ = load_strict(RIG_MANIFEST_PATH, "rig-manifest", _TestJsonError)

    def test_profile_schema_safety_boundaries_and_materials(self) -> None:
        p = self.profile
        self.assertEqual(p["schema"], "humanoid-robotics/robot-profile/1")
        self.assertEqual(p["id"], "anthro-01")
        self.assertEqual(p["stage"], "digital_concept")

        bounds = p["boundaries"]
        self.assertTrue(bounds["simulation_only"])
        self.assertFalse(bounds["physical_operation_authorized"])
        self.assertFalse(bounds["manufacturing_release"])
        self.assertTrue(bounds["human_review_required"])
        self.assertTrue(bounds["gates_unresolved"])

        for key in (
            "whole_body_simulation",
            "balance_and_contact",
            "measured_stopping",
            "protective_functions",
            "manufacturing_release",
        ):
            self.assertEqual(p["evidence"][key], "missing")

        self.assertEqual(p["covering_default"], "none")
        self.assertEqual(
            p["available_coverings"],
            ["none", "legacy_printed_shell", "printed_polymer", "printed_metal", "bioprinted_skin"],
        )

        mats = p["materials"]
        self.assertEqual(mats["bones_primary"]["material"], "Ti-6Al-4V")
        self.assertEqual(mats["bones_axial"]["material"], "carbon-fiber composite")
        self.assertIn("electrohydraulic", mats["muscles"]["material"])
        self.assertEqual(mats["tendons"]["material"], "UHMWPE cable")
        self.assertEqual(mats["joints"]["material"], "PEEK/ceramic bearing")

        src = p["anatomy_source"]
        self.assertEqual(src["repository"], "MyoHub/myo_sim")
        self.assertEqual(src["package"], "myo-sim==0.2.5")
        self.assertEqual(src["model"], "myofullbody")
        self.assertEqual(src["license"], "Apache-2.0")
        self.assertTrue((REPO_ROOT / src["license_file"]).is_file())
        self.assertTrue((REPO_ROOT / src["notice_file"]).is_file())

        arts = p["model_artifacts"]
        self.assertEqual(arts["build_manifest"], "robots/anthro-01/model/build-manifest.json")
        self.assertEqual(arts["rig_manifest"], "robots/anthro-01/model/rig-manifest.json")
        self.assertEqual(arts["physics_xml"], "robots/anthro-01/model/anthro01_physics.xml")

    def test_attribution_files_present_and_ascii(self) -> None:
        notice = NOTICE_PATH.read_text(encoding="utf-8")
        lic = LICENSE_PATH.read_text(encoding="utf-8")
        self.assertTrue(notice.isascii())
        self.assertTrue(lic.isascii())
        self.assertIn("MyoHub/myo_sim", notice)
        self.assertIn("myo-sim==0.2.5", notice)
        self.assertIn("Caggiano", notice)
        self.assertIn("Apache License", lic)
        self.assertIn("Version 2.0, January 2004", lic)

    def test_build_manifest_integrity_and_size_budgets(self) -> None:
        bm = self.build_manifest
        self.assertEqual(bm["schema"], "humanoid-robotics/anthro-build-manifest/1")
        self.assertEqual(bm["budget_bytes"], TOTAL_BUDGET_BYTES)

        listed_paths: set[str] = set()
        sum_bytes = 0
        for entry in bm["files"]:
            rel = entry["path"]
            self.assertNotIn(rel, listed_paths)
            listed_paths.add(rel)
            fpath = MODEL_DIR / rel
            self.assertTrue(fpath.is_file(), f"Missing listed file: {rel}")
            raw = fpath.read_bytes()
            self.assertEqual(len(raw), entry["bytes"], f"Byte length mismatch: {rel}")
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"], f"SHA-256 mismatch: {rel}")
            sum_bytes += len(raw)

        self.assertEqual(sum_bytes, bm["total_bytes"])
        self.assertIn("anthro01_physics.xml", listed_paths)
        self.assertIn("rig-manifest.json", listed_paths)

        # Ensure no unlisted stray files exist under robots/anthro-01/model/.
        actual_files = {
            p.relative_to(MODEL_DIR).as_posix()
            for p in MODEL_DIR.rglob("*")
            if p.is_file()
        }
        self.assertEqual(actual_files - {"build-manifest.json"}, listed_paths)

        total_dir_bytes = sum(p.stat().st_size for p in MODEL_DIR.rglob("*") if p.is_file())
        self.assertLessEqual(total_dir_bytes, TOTAL_BUDGET_BYTES)
        self.assertLessEqual(PHYSICS_XML_PATH.stat().st_size, PHYSICS_XML_BUDGET_BYTES)

        tris = bm["lod_total_tris"]
        self.assertTrue(30000 <= tris["lod0"] <= 50000, f"Unexpected LOD0 tris: {tris['lod0']}")
        self.assertTrue(10000 <= tris["lod1"] <= 20000, f"Unexpected LOD1 tris: {tris['lod1']}")
        self.assertTrue(4000 <= tris["lod2"] <= 9000, f"Unexpected LOD2 tris: {tris['lod2']}")

    def test_rig_manifest_counts_meshes_and_postures(self) -> None:
        rig = self.rig
        self.assertEqual(rig["schema"], "humanoid-robotics/anthro-rig/1")

        summary = rig["model_summary"]
        self.assertEqual(summary["nbody"], 104)
        self.assertEqual(summary["njnt"], 123)
        self.assertEqual(summary["nq"], 129)
        self.assertEqual(summary["nv"], 128)
        self.assertEqual(summary["nu"], 416)
        self.assertEqual(summary["ntendon"], 424)
        self.assertEqual(summary["nsite"], 2042)
        self.assertEqual(summary["neq"], 51)
        self.assertAlmostEqual(summary["total_mass_kg"], 84.264988, places=3)
        self.assertTrue(1.60 <= summary["standing_height_m"] <= 1.78)

        self.assertEqual(len(rig["bodies"]), 104)
        self.assertEqual(len(rig["joints"]), 123)
        self.assertEqual(len(rig["equality_couplings"]), 51)
        self.assertEqual(len(rig["sites"]), 2042)
        self.assertEqual(len(rig["tendons"]), 424)
        self.assertEqual(len(rig["muscles"]), 416)
        self.assertGreaterEqual(len(rig["golden_fk"]), 9)

        # Verify joint type breakdown.
        jtype_counts: dict[str, int] = {}
        for j in rig["joints"]:
            jtype_counts[j["type"]] = jtype_counts.get(j["type"], 0) + 1
        self.assertEqual(jtype_counts, {"free": 1, "slide": 10, "hinge": 112})

        # Verify bodies material classes & finger/wrist mesh triangle floors.
        valid_mats = {"titanium", "carbon", "skull_sensor"}
        visual_body_count = 0
        for body in rig["bodies"]:
            self.assertIn(body["material_class"], valid_mats)
            for ref in body["mesh_refs"]:
                visual_body_count += 1
                self.assertEqual(ref["pos"], [0.0, 0.0, 0.0])
                self.assertEqual(ref["quat"], [1.0, 0.0, 0.0, 0.0])
                for lod in ("lod0", "lod1", "lod2"):
                    self.assertTrue((MODEL_DIR / ref[lod]).is_file())
                low = body["name"].lower()
                if any(tok in low for tok in SMALL_BONE_TOKENS):
                    self.assertGreaterEqual(ref["lod_tris"]["lod0"], 48, body["name"])
                    self.assertGreaterEqual(ref["lod_tris"]["lod1"], 28, body["name"])
                    self.assertGreaterEqual(ref["lod_tris"]["lod2"], 16, body["name"])
        self.assertEqual(visual_body_count, 86)

        # Verify muscle_groups covers all 416 muscles without duplicates.
        grouped = [m for names in rig["muscle_groups"].values() for m in names]
        muscle_names = {m["name"] for m in rig["muscles"]}
        self.assertEqual(len(grouped), 416)
        self.assertEqual(set(grouped), muscle_names)

        # Verify hand postures reference valid joints strictly within range.
        joint_by_name = {j["name"]: j for j in rig["joints"]}
        for required_pose in ("open", "power_grasp", "pinch", "standing_myosim"):
            self.assertIn(required_pose, rig["hand_postures"])
        for pname, jmap in rig["hand_postures"].items():
            self.assertGreater(len(jmap), 0, pname)
            for jname, val in jmap.items():
                self.assertIn(jname, joint_by_name, f"{pname}: unknown joint {jname}")
                jmeta = joint_by_name[jname]
                if jmeta["limited"]:
                    lo, hi = jmeta["range"]
                    self.assertTrue(lo - 1e-6 <= val <= hi + 1e-6, f"{pname}.{jname}={val} not in [{lo}, {hi}]")

    def test_physics_xml_structure_no_meshes_and_explicit_inertials(self) -> None:
        xml_text = PHYSICS_XML_PATH.read_text(encoding="utf-8")
        self.assertTrue(xml_text.isascii())
        root = ET.fromstring(xml_text)

        compiler = root.find("compiler")
        if compiler is not None:
            self.assertNotIn("meshdir", compiler.attrib)
            self.assertNotIn("texturedir", compiler.attrib)

        self.assertEqual(len(list(root.iter("mesh"))), 0)
        for geom in root.iter("geom"):
            self.assertNotEqual(geom.get("type"), "mesh")
            self.assertNotIn("mesh", geom.attrib)

        wb = root.find("worldbody")
        self.assertIsNotNone(wb)
        bodies = list(wb.iter("body"))
        self.assertEqual(len(bodies), 103)
        for body in bodies:
            self.assertIsNotNone(
                body.find("inertial"),
                f"Body {body.get('name')!r} missing explicit <inertial>",
            )

        # Assert all nested <default> class names are non-empty and unique.
        top_defaults = root.findall("default")
        self.assertEqual(len(top_defaults), 1)
        seen_classes: set[str] = set()
        for child in top_defaults[0].iter("default"):
            if child is top_defaults[0]:
                continue
            cls_name = child.get("class")
            self.assertIsNotNone(cls_name, "Nested <default> missing class attribute")
            self.assertTrue(cls_name.strip(), "Nested <default> has empty class attribute")
            self.assertNotIn(cls_name, seen_classes, f"Duplicate <default class={cls_name!r}>")
            seen_classes.add(cls_name)
        self.assertGreater(len(seen_classes), 0)

    def test_visual_meshes_preserve_aabb_extents_and_torso_components(self) -> None:
        visual_bodies = [b for b in self.rig["bodies"] if b["mesh_refs"]]
        self.assertEqual(len(visual_bodies), 86)

        for body in visual_bodies:
            bname = body["name"]
            orig_aabb = body["mesh_refs"][0]["orig_aabb"]
            orig_min = tuple(float(x) for x in orig_aabb["min"])
            orig_max = tuple(float(x) for x in orig_aabb["max"])

            v0, f0 = _load_obj_verts_faces(MODEL_DIR / "meshes" / f"{bname}_lod0.obj")
            v1, f1 = _load_obj_verts_faces(MODEL_DIR / "meshes" / f"{bname}_lod1.obj")
            v2, f2 = _load_obj_verts_faces(MODEL_DIR / "meshes" / f"{bname}_lod2.obj")
            self.assertGreater(len(f0), 0, bname)
            self.assertGreater(len(f1), 0, bname)
            self.assertGreater(len(f2), 0, bname)

            lo0, hi0 = _obj_bounds(v0)
            for lod_label, verts, faces in (("lod0", v0, f0), ("lod1", v1, f1), ("lod2", v2, f2)):
                n_degen, n_sliver, max_asp = _obj_triangle_quality(verts, faces, aspect_limit=40.0)
                self.assertEqual(n_degen, 0, f"{bname} {lod_label} has {n_degen} degenerate tris")
                sliver_frac = n_sliver / len(faces)
                self.assertLessEqual(
                    sliver_frac,
                    0.01,
                    f"{bname} {lod_label} has {100.0 * sliver_frac:.2f}% tris > 40 aspect (max={max_asp:.1f})",
                )
                lo, hi = _obj_bounds(verts)
                for axis_idx in range(3):
                    overshoot_orig = max(hi[axis_idx] - orig_max[axis_idx], orig_min[axis_idx] - lo[axis_idx])
                    self.assertLessEqual(
                        overshoot_orig,
                        0.002 + 1e-5,
                        f"{bname} {lod_label} axis {axis_idx} exceeds orig AABB by {overshoot_orig * 1000.0:.3f} mm",
                    )
                    if lod_label != "lod0":
                        overshoot_lod0 = max(hi[axis_idx] - hi0[axis_idx], lo0[axis_idx] - lo[axis_idx])
                        self.assertLessEqual(
                            overshoot_lod0,
                            0.002 + 1e-5,
                            f"{bname} {lod_label} axis {axis_idx} exceeds LOD0 AABB by {overshoot_lod0 * 1000.0:.3f} mm",
                        )

            e0 = _obj_extents(v0)
            e1 = _obj_extents(v1)
            e2 = _obj_extents(v2)
            for axis_idx in range(3):
                if e0[axis_idx] < 1e-6:
                    continue
                r1 = e1[axis_idx] / e0[axis_idx]
                r2 = e2[axis_idx] / e0[axis_idx]
                self.assertGreaterEqual(
                    r1, 0.85, f"{bname} LOD1 axis {axis_idx} extent ratio {r1:.4f} < 0.85"
                )
                self.assertGreaterEqual(
                    r2, 0.75, f"{bname} LOD2 axis {axis_idx} extent ratio {r2:.4f} < 0.75"
                )

            if bname == "torso":
                min_sternum = {"lod0": 650, "lod1": 350, "lod2": 200}
                for lod_label, verts, faces in (("lod0", v0, f0), ("lod1", v1, f1), ("lod2", v2, f2)):
                    ext = _obj_extents(verts)
                    comps = _count_connected_components(len(verts), faces)
                    self.assertEqual(
                        comps, 37, f"torso {lod_label} expected 37 anatomical components, got {comps}"
                    )
                    n_bdy, n_nonman, max_edge = _obj_edge_topology(verts, faces)
                    self.assertEqual(n_bdy, 0, f"torso {lod_label} has {n_bdy} boundary edges")
                    self.assertEqual(n_nonman, 0, f"torso {lod_label} has {n_nonman} non-manifold edges")
                    self.assertLessEqual(
                        max_edge,
                        0.040 + 1e-5,
                        f"torso {lod_label} max_edge={max_edge * 1000.0:.2f} mm > 40.0 mm",
                    )
                    sternum_tris = _max_component_faces(len(verts), faces)
                    self.assertGreaterEqual(
                        sternum_tris,
                        min_sternum[lod_label],
                        f"torso {lod_label} sternum+costal arch tris={sternum_tris} < {min_sternum[lod_label]}",
                    )
                    self.assertTrue(0.18 <= ext[0] <= 0.23, f"torso {lod_label} X extent {ext[0]:.4f}")
                    self.assertTrue(0.29 <= ext[1] <= 0.33, f"torso {lod_label} Y extent {ext[1]:.4f}")
                    self.assertTrue(0.25 <= ext[2] <= 0.30, f"torso {lod_label} Z extent {ext[2]:.4f}")

    def test_zero_host_paths_and_pure_ascii(self) -> None:
        text_files = [
            PROFILE_PATH,
            README_PATH,
            NOTICE_PATH,
            LICENSE_PATH,
            PHYSICS_XML_PATH,
            RIG_MANIFEST_PATH,
            BUILD_MANIFEST_PATH,
            BUILDER_PATH,
            Path(__file__).resolve(),
            *sorted((MODEL_DIR / "meshes").glob("*.obj")),
        ]
        for path in text_files:
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII content in {path.name}")
            match = FORBIDDEN_PATH_RE.search(raw)
            self.assertIsNone(match, f"Forbidden host path in {path.name}: {match}")

    def test_pure_python_fk_and_couplings_on_golden_samples(self) -> None:
        rig = self.rig
        sites_by_name = {s["name"]: s for s in rig["sites"]}
        body_id_by_name = {b["name"]: int(b["id"]) for b in rig["bodies"]}

        max_pos_err = 0.0
        max_ang_err = 0.0
        max_site_err = 0.0
        max_coup_err = 0.0

        for sample in rig["golden_fk"]:
            qpos_ref = sample["qpos"]
            self.assertEqual(len(qpos_ref), 129)
            self.assertEqual(len(sample["body_xpos"]), 104)
            self.assertEqual(len(sample["body_xquat"]), 104)
            self.assertGreaterEqual(len(sample["sample_sites"]), 20)

            # Non-circular coupling test: zero out all active driven joints, then
            # recompute them purely from equality_couplings before running FK.
            qpos_reconstructed = [float(x) for x in qpos_ref]
            for eq in rig["equality_couplings"]:
                if eq["active"]:
                    qpos_reconstructed[int(eq["driven_qposadr"])] = 0.0

            for eq in rig["equality_couplings"]:
                if not eq["active"]:
                    continue
                c0, c1, c2, c3, c4 = eq["polycoef"]
                driven_adr = int(eq["driven_qposadr"])
                y0 = float(eq["driven_qpos0"])
                if eq["driver_qposadr"] is None:
                    computed_y = y0 + c0
                else:
                    x = float(qpos_reconstructed[int(eq["driver_qposadr"])])
                    x0 = float(eq["driver_qpos0"])
                    dx = x - x0
                    computed_y = y0 + c0 + dx * (c1 + dx * (c2 + dx * (c3 + dx * c4)))
                qpos_reconstructed[driven_adr] = computed_y
                max_coup_err = max(max_coup_err, abs(computed_y - float(qpos_ref[driven_adr])))

            # Reconstruct body poses via pure-stdlib FK from the coupling-reconstructed qpos.
            xpos, xquat = _pure_python_fk(rig, qpos_reconstructed)
            for bid in range(104):
                ref_p = sample["body_xpos"][bid]
                ref_q = tuple(float(x) for x in sample["body_xquat"][bid])
                perr = math.sqrt(
                    (xpos[bid][0] - ref_p[0]) ** 2
                    + (xpos[bid][1] - ref_p[1]) ** 2
                    + (xpos[bid][2] - ref_p[2]) ** 2
                )
                aerr = _quat_angle_error(xquat[bid], ref_q)
                max_pos_err = max(max_pos_err, perr)
                max_ang_err = max(max_ang_err, aerr)

            # Reconstruct all 20 sample site world positions.
            for sname, ref_sp in sample["sample_sites"].items():
                smeta = sites_by_name[sname]
                bid = body_id_by_name[smeta["body"]]
                s_local = tuple(float(x) for x in smeta["pos"])
                s_world = _vec_add(xpos[bid], _quat_rot(xquat[bid], s_local))
                serr = math.sqrt(
                    (s_world[0] - ref_sp[0]) ** 2
                    + (s_world[1] - ref_sp[1]) ** 2
                    + (s_world[2] - ref_sp[2]) ** 2
                )
                max_site_err = max(max_site_err, serr)

        self.assertLess(max_coup_err, 1e-5, f"Coupling residual too large: {max_coup_err:.3e}")
        self.assertLess(max_pos_err, 1e-4, f"Pure-Python FK pos error too large: {max_pos_err:.3e} m")
        self.assertLess(max_ang_err, 1e-3, f"Pure-Python FK quat error too large: {max_ang_err:.3e} rad")
        self.assertLess(max_site_err, 1e-4, f"Pure-Python FK site error too large: {max_site_err:.3e} m")


@unittest.skipUnless(HAS_MUJOCO, "mujoco not installed")
class AnthroModelMuJoCoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = mujoco.MjModel.from_xml_path(str(PHYSICS_XML_PATH))
        cls.rig, _ = load_strict(RIG_MANIFEST_PATH, "rig-manifest", _TestJsonError)

    def test_mujoco_model_counts(self) -> None:
        m = self.model
        self.assertEqual(m.nbody, 104)
        self.assertEqual(m.njnt, 123)
        self.assertEqual(m.nq, 129)
        self.assertEqual(m.nv, 128)
        self.assertEqual(m.nu, 416)
        self.assertEqual(m.ntendon, 424)
        self.assertEqual(m.nsite, 2042)
        self.assertEqual(m.neq, 51)
        self.assertEqual(m.nmesh, 0)

    def test_mujoco_golden_fk_matches_manifest_within_1e_6(self) -> None:
        m = self.model
        data = mujoco.MjData(m)
        max_pos_err = 0.0
        max_quat_err = 0.0
        max_site_err = 0.0

        for sample in self.rig["golden_fk"]:
            data.qpos[:] = sample["qpos"]
            mujoco.mj_fwdPosition(m, data)

            for b in range(m.nbody):
                for k in range(3):
                    max_pos_err = max(max_pos_err, abs(float(data.xpos[b, k]) - float(sample["body_xpos"][b][k])))
                ref_q = sample["body_xquat"][b]
                same = max(abs(float(data.xquat[b, k]) - float(ref_q[k])) for k in range(4))
                flip = max(abs(float(data.xquat[b, k]) + float(ref_q[k])) for k in range(4))
                max_quat_err = max(max_quat_err, min(same, flip))

            for sname, ref_sp in sample["sample_sites"].items():
                actual_sp = data.site(sname).xpos
                for k in range(3):
                    max_site_err = max(max_site_err, abs(float(actual_sp[k]) - float(ref_sp[k])))

        self.assertLess(max_pos_err, 1e-6, f"MuJoCo body xpos diff: {max_pos_err:.3e}")
        self.assertLess(max_quat_err, 1e-6, f"MuJoCo body xquat diff: {max_quat_err:.3e}")
        self.assertLess(max_site_err, 1e-6, f"MuJoCo sample site diff: {max_site_err:.3e}")

    def test_mujoco_500_step_tonic_rollout_remains_finite(self) -> None:
        m = self.model
        data = mujoco.MjData(m)
        data.ctrl[:] = 0.05
        for _ in range(500):
            mujoco.mj_step(m, data)

        for label, arr in (
            ("qpos", data.qpos),
            ("qvel", data.qvel),
            ("act", data.act),
            ("qacc", data.qacc),
        ):
            for idx, val in enumerate(arr):
                self.assertTrue(math.isfinite(float(val)), f"Non-finite {label}[{idx}]={val}")


if __name__ == "__main__":
    unittest.main()
