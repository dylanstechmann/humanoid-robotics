"""Acceptance tests for Anthro-01 model audit, calibration_tote, and MjSpec composer (R2).

Stdlib tests execute under ``PYTHONPATH=src python3 -B -m unittest discover -s tests``
with zero third-party dependencies. MuJoCo 4.1.0 tests run automatically whenever
``mujoco`` and ``numpy`` are importable.
"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    from tools.anthro.compose_anthro_scene import (
        COVERING_MODES,
        DEFAULT_COVERINGS_JSON,
        DEFAULT_PHYSICS_XML,
        DEFAULT_PROP_XML,
        DEFAULT_TOTE_XML,
        DEFAULT_WORKBENCH_XML,
        HAIR_PIGMENTS,
        IRIS_PIGMENTS,
        WORKBENCH_SURFACE_Z,
        build_anthro_visual_spec,
        write_composed_xml,
    )

    HAS_MUJOCO = True
except ImportError:
    mujoco = None
    np = None
    COVERING_MODES = (
        "none",
        "legacy_printed_shell",
        "printed_polymer",
        "printed_metal",
        "bioprinted_skin",
    )
    HAIR_PIGMENTS = ()
    IRIS_PIGMENTS = ()
    WORKBENCH_SURFACE_Z = 0.800
    DEFAULT_COVERINGS_JSON = REPO_ROOT / "robots" / "anthro-01" / "coverings.json"
    DEFAULT_PHYSICS_XML = (
        REPO_ROOT / "robots" / "anthro-01" / "model" / "anthro01_physics.xml"
    )
    DEFAULT_TOTE_XML = (
        REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_tote" / "model.xml"
    )
    DEFAULT_WORKBENCH_XML = (
        REPO_ROOT / "robots" / "anthro-01" / "assets" / "workbench_table" / "model.xml"
    )
    DEFAULT_PROP_XML = (
        REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_vial" / "model.xml"
    )
    build_anthro_visual_spec = None
    write_composed_xml = None
    HAS_MUJOCO = False

AUDIT_DOC_PATH = REPO_ROOT / "docs" / "anthro-01-model-audit.md"
WORKBENCH_BUILDER_PATH = REPO_ROOT / "tools" / "anthro" / "build_anthro_workbench_asset.py"
WORKBENCH_PROP_BUILDER_PATH = (
    REPO_ROOT / "tools" / "anthro" / "build_workbench_and_prop_assets.py"
)
COMPOSER_PATH = REPO_ROOT / "tools" / "anthro" / "compose_anthro_scene.py"
WORKBENCH_QP_PATH = REPO_ROOT / "tools" / "anthro" / "workbench_reach_qp.py"
TOTE_DIR = REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_tote"
TOTE_XML_PATH = TOTE_DIR / "model.xml"
TOTE_MESHES_DIR = TOTE_DIR / "meshes"
TOTE_TEXTURES_DIR = TOTE_DIR / "textures"

WORKBENCH_DIR = REPO_ROOT / "robots" / "anthro-01" / "assets" / "workbench_table"
WORKBENCH_XML_PATH = WORKBENCH_DIR / "model.xml"
WORKBENCH_MESHES_DIR = WORKBENCH_DIR / "meshes"
WORKBENCH_TEXTURES_DIR = WORKBENCH_DIR / "textures"

VIAL_DIR = REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_vial"
VIAL_XML_PATH = VIAL_DIR / "model.xml"
VIAL_MESHES_DIR = VIAL_DIR / "meshes"
VIAL_TEXTURES_DIR = VIAL_DIR / "textures"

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


class AnthroAssetsStdlibTests(unittest.TestCase):
    def test_required_files_exist_pure_ascii_and_zero_host_paths(self) -> None:
        required_files = [
            AUDIT_DOC_PATH,
            WORKBENCH_BUILDER_PATH,
            COMPOSER_PATH,
            WORKBENCH_QP_PATH,
            TOTE_XML_PATH,
            TOTE_TEXTURES_DIR / "tote_basecolor.png",
            TOTE_TEXTURES_DIR / "tote_roughness.png",
            TOTE_TEXTURES_DIR / "tote_normal.png",
        ]
        for path in required_files:
            self.assertTrue(path.is_file(), f"Missing expected M2 artifact: {path}")

        obj_files = sorted(TOTE_MESHES_DIR.glob("*.obj"))
        self.assertGreaterEqual(len(obj_files), 12)
        self.assertTrue((TOTE_MESHES_DIR / "tote_vis.obj").is_file())

        text_paths = [
            AUDIT_DOC_PATH,
            WORKBENCH_BUILDER_PATH,
            COMPOSER_PATH,
            WORKBENCH_QP_PATH,
            TOTE_XML_PATH,
            *obj_files,
            Path(__file__).resolve(),
        ]
        for path in text_paths:
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII character in {path.name}")
            match = FORBIDDEN_PATH_RE.search(raw)
            self.assertIsNone(
                match, f"Forbidden host path substring in {path.name}: {match}"
            )

    def test_audit_doc_records_safety_non_mutation_and_numeric_findings(self) -> None:
        text = AUDIT_DOC_PATH.read_text(encoding="utf-8")
        required_tokens = (
            "simulation_only: true",
            "physical_operation_authorized: false",
            "manufacturing_release: false",
            "robots/anthro-01/model/",
            "build_anthro_model.py check",
            "261",
            "103",
            "104",
            "310",
            "416",
            "424",
            "51",
            "r_foot",
            "r_toes",
            "l_foot",
            "l_toes",
            "500",
            "1.000",
        )
        for token in required_tokens:
            self.assertIn(
                token,
                text,
                f"docs/anthro-01-model-audit.md missing expected audit token: {token}",
            )

    def test_calibration_tote_xml_structure_and_collision_vertex_budgets(self) -> None:
        root = ET.fromstring(TOTE_XML_PATH.read_text(encoding="utf-8"))
        self.assertEqual(root.tag, "mujoco")
        self.assertEqual(root.get("model"), "calibration_tote")
        self.assertEqual(root.findall(".//freejoint"), [])

        bodies = root.findall("./worldbody/body")
        self.assertEqual(len(bodies), 1)
        tote_body = bodies[0]
        self.assertEqual(tote_body.get("name"), "calibration_tote")

        geoms = tote_body.findall("geom")
        vis_geoms = [g for g in geoms if g.get("class") == "visual"]
        col_geoms = [g for g in geoms if g.get("class") == "collision"]
        self.assertEqual(len(vis_geoms), 1)
        self.assertEqual(len(col_geoms), 11)

        sites = {s.get("name"): s for s in tote_body.findall("site")}
        for sname in ("left_handle_site", "right_handle_site", "interior_center_site"):
            self.assertIn(sname, sites)
            self.assertEqual(sites[sname].get("group"), "4")

        for col_obj in sorted(TOTE_MESHES_DIR.glob("*_col.obj")):
            vertex_count = sum(
                1
                for line in col_obj.read_text(encoding="utf-8").splitlines()
                if line.startswith("v ")
            )
            self.assertGreater(vertex_count, 0, col_obj.name)
            self.assertLessEqual(vertex_count, 64, col_obj.name)

    def test_workbench_table_and_calibration_vial_assets_structure_and_hygiene(self) -> None:
        required_files = [
            WORKBENCH_PROP_BUILDER_PATH,
            WORKBENCH_XML_PATH,
            WORKBENCH_TEXTURES_DIR / "workbench_top_basecolor.png",
            WORKBENCH_TEXTURES_DIR / "workbench_top_roughness.png",
            WORKBENCH_TEXTURES_DIR / "workbench_top_normal.png",
            WORKBENCH_TEXTURES_DIR / "workbench_frame_basecolor.png",
            WORKBENCH_TEXTURES_DIR / "workbench_frame_roughness.png",
            WORKBENCH_TEXTURES_DIR / "workbench_frame_normal.png",
            VIAL_XML_PATH,
            VIAL_TEXTURES_DIR / "vial_body_basecolor.png",
            VIAL_TEXTURES_DIR / "vial_body_roughness.png",
            VIAL_TEXTURES_DIR / "vial_body_normal.png",
            VIAL_TEXTURES_DIR / "vial_cap_basecolor.png",
            VIAL_TEXTURES_DIR / "vial_cap_roughness.png",
            VIAL_TEXTURES_DIR / "vial_cap_normal.png",
        ]
        for path in required_files:
            self.assertTrue(path.is_file(), f"Missing expected M12 asset file: {path}")

        wb_objs = sorted(WORKBENCH_MESHES_DIR.glob("*.obj"))
        vial_objs = sorted(VIAL_MESHES_DIR.glob("*.obj"))
        self.assertGreaterEqual(len(wb_objs), 14)
        self.assertGreaterEqual(len(vial_objs), 5)

        for path in (
            WORKBENCH_PROP_BUILDER_PATH,
            WORKBENCH_XML_PATH,
            VIAL_XML_PATH,
            *wb_objs,
            *vial_objs,
        ):
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII character in {path.name}")
            self.assertIsNone(
                FORBIDDEN_PATH_RE.search(raw),
                f"Forbidden host path substring in {path.name}",
            )

        # Verify workbench_table XML structure & <=64-vert collision hulls
        wb_root = ET.fromstring(WORKBENCH_XML_PATH.read_text(encoding="utf-8"))
        self.assertEqual(wb_root.get("model"), "workbench_table")
        self.assertEqual(wb_root.findall(".//freejoint"), [])
        wb_body = wb_root.findall("./worldbody/body")[0]
        self.assertEqual(wb_body.get("name"), "workbench_table")
        self.assertEqual(len([g for g in wb_body.findall("geom") if g.get("class") == "visual"]), 2)
        self.assertEqual(len([g for g in wb_body.findall("geom") if g.get("class") == "collision"]), 12)
        for col_obj in sorted(WORKBENCH_MESHES_DIR.glob("*_col.obj")):
            vcount = sum(
                1 for line in col_obj.read_text(encoding="utf-8").splitlines() if line.startswith("v ")
            )
            self.assertGreater(vcount, 0, col_obj.name)
            self.assertLessEqual(vcount, 64, col_obj.name)

        # Verify calibration_vial XML structure & <=64-vert collision hulls
        vial_root = ET.fromstring(VIAL_XML_PATH.read_text(encoding="utf-8"))
        self.assertEqual(vial_root.get("model"), "calibration_vial")
        self.assertEqual(vial_root.findall(".//freejoint"), [])
        vial_body = vial_root.findall("./worldbody/body")[0]
        self.assertEqual(vial_body.get("name"), "calibration_vial")
        self.assertEqual(len([g for g in vial_body.findall("geom") if g.get("class") == "visual"]), 2)
        self.assertEqual(len([g for g in vial_body.findall("geom") if g.get("class") == "collision"]), 3)
        for col_obj in sorted(VIAL_MESHES_DIR.glob("*_col.obj")):
            vcount = sum(
                1 for line in col_obj.read_text(encoding="utf-8").splitlines() if line.startswith("v ")
            )
            self.assertGreater(vcount, 0, col_obj.name)
            self.assertLessEqual(vcount, 64, col_obj.name)

    def test_m18_unwelded_manipulation_hygiene_and_safety_markers(self) -> None:
        uw_path = REPO_ROOT / "tools" / "anthro" / "unwelded_manipulation_qp.py"
        bm_path = REPO_ROOT / "tools" / "anthro" / "bimanual_tote_qp.py"
        wb_path = REPO_ROOT / "tools" / "anthro" / "workbench_reach_qp.py"
        host_re = re.compile(
            "|".join(("/work" + "space/", "/ho" + "me/", "/Us" + "ers/", r"[A-Za-z]:\\"))
        )
        for path in (uw_path, bm_path, wb_path):
            self.assertTrue(path.is_file(), str(path))
            raw = path.read_bytes()
            raw.decode("ascii")
            text = raw.decode("ascii")
            self.assertIsNone(host_re.search(text), f"host path found in {path}")
        uw_text = uw_path.read_text(encoding="ascii")
        self.assertIn("UNWELDED_PICK_PLACE_SCHEMA", uw_text)
        self.assertIn("UNWELDED_VIAL_TO_TOTE_SCHEMA", uw_text)
        self.assertIn("UNWELDED_BIMANUAL_TOTE_SCHEMA", uw_text)
        self.assertIn("UNWELDED_MANIPULATION_SUITE_SCHEMA", uw_text)
        self.assertIn('"simulation_only": True', uw_text)
        self.assertIn('"physical_operation_authorized": False', uw_text)
        self.assertIn('"manufacturing_release": False', uw_text)

    def test_m19_bipedal_stepping_and_unwelded_gauntlet_hygiene_and_tokens(self) -> None:
        bs_path = REPO_ROOT / "tools" / "anthro" / "bipedal_step_qp.py"
        uw_path = REPO_ROOT / "tools" / "anthro" / "unwelded_manipulation_qp.py"
        wb_path = REPO_ROOT / "tools" / "anthro" / "workbench_reach_qp.py"
        host_re = re.compile(
            "|".join(("/work" + "space/", "/ho" + "me/", "/Us" + "ers/", r"[A-Za-z]:\\"))
        )
        for path in (bs_path, uw_path, wb_path):
            self.assertTrue(path.is_file(), str(path))
            raw = path.read_bytes()
            text = raw.decode("ascii")
            self.assertIsNone(host_re.search(text), f"host path found in {path}")
        bs_text = bs_path.read_text(encoding="ascii")
        for tok in (
            "BIPEDAL_STEP_SCHEMA",
            "BIPEDAL_STEP_SUITE_SCHEMA",
            "UnweldedBipedalStepController",
            "run_bipedal_step_harness",
            "run_bipedal_step_suite",
            '"simulation_only": True',
            '"physical_operation_authorized": False',
            '"manufacturing_release": False',
            '"pelvis_weld_equality_present"',
            '"external_stabilizing_wrench_used"',
        ):
            self.assertIn(tok, bs_text)
        uw_text = uw_path.read_text(encoding="ascii")
        for tok in (
            "UNWELDED_PERTURBATION_GAUNTLET_SCHEMA",
            "UNWELDED_CHAINED_WORKFLOW_SCHEMA",
            "UNWELDED_CHAINED_WORKFLOW_SUITE_SCHEMA",
            "DEFAULT_UNWELDED_GAUNTLET_SPECS",
            "UnweldedChainedWorkflowStepper",
            "run_unwelded_perturbation_gauntlet",
            "run_unwelded_chained_workflow_harness",
            "run_unwelded_chained_workflow_suite",
        ):
            self.assertIn(tok, uw_text)


@unittest.skipUnless(HAS_MUJOCO, "mujoco and numpy are required")
class AnthroAssetsMuJoCoTests(unittest.TestCase):
    def test_calibration_tote_compiles_with_expected_groups_mass_and_sites(self) -> None:
        model = mujoco.MjModel.from_xml_path(str(TOTE_XML_PATH))
        data = mujoco.MjData(model)

        self.assertEqual(model.nbody, 2)
        self.assertEqual(model.njnt, 0)
        self.assertAlmostEqual(float(np.sum(model.body_mass)), 1.20, places=2)

        vis_gid = model.geom("tote_visual").id
        self.assertEqual(int(model.geom_group[vis_gid]), 2)
        self.assertEqual(int(model.geom_contype[vis_gid]), 0)
        self.assertEqual(int(model.geom_conaffinity[vis_gid]), 0)

        col_count = 0
        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if gname and gname.endswith("_col"):
                col_count += 1
                self.assertEqual(int(model.geom_group[gid]), 3, gname)
                self.assertEqual(int(model.geom_contype[gid]), 1, gname)
                self.assertEqual(int(model.geom_conaffinity[gid]), 1, gname)
        self.assertEqual(col_count, 11)

        for sname in ("left_handle_site", "right_handle_site", "interior_center_site"):
            sid = model.site(sname).id
            self.assertEqual(int(model.site_group[sid]), 4, sname)

        mujoco.mj_forward(model, data)
        for _ in range(10):
            mujoco.mj_step(model, data)
        self.assertTrue(np.all(np.isfinite(data.xpos)))

    def test_compose_anthro_scene_modes_compile_and_preserve_kinematics(self) -> None:
        canon_m = mujoco.MjModel.from_xml_path(str(DEFAULT_PHYSICS_XML))
        canon_d = mujoco.MjData(canon_m)
        mujoco.mj_fwdPosition(canon_m, canon_d)

        for covering in ("none", "printed_polymer"):
            spec = build_anthro_visual_spec(lod="lod1", covering=covering)
            m = spec.compile()
            d = mujoco.MjData(m)
            mujoco.mj_fwdPosition(m, d)

            self.assertEqual(m.nbody, 104)
            self.assertEqual(m.nu, 416)
            self.assertEqual(m.nq, canon_m.nq)
            self.assertEqual(m.nv, canon_m.nv)
            self.assertEqual(m.neq, canon_m.neq)
            np.testing.assert_allclose(m.body_mass, canon_m.body_mass, atol=1e-9, rtol=0.0)
            np.testing.assert_allclose(d.xpos, canon_d.xpos, atol=1e-12, rtol=0.0)

            canon_names = {
                mujoco.mj_id2name(canon_m, mujoco.mjtObj.mjOBJ_GEOM, gid)
                for gid in range(canon_m.ngeom)
            }
            added_vis = 0
            added_polymer = 0
            for gid in range(m.ngeom):
                gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)
                if gname not in canon_names:
                    self.assertEqual(int(m.geom_group[gid]), 2, gname)
                    self.assertEqual(int(m.geom_contype[gid]), 0, gname)
                    self.assertEqual(int(m.geom_conaffinity[gid]), 0, gname)
                    if gname and gname.endswith("_visual"):
                        added_vis += 1
                    elif gname and (
                        gname.endswith("_polymer_shell")
                        or gname.endswith("_polymer_collar")
                    ):
                        added_polymer += 1

            self.assertEqual(added_vis, 86)
            if covering == "none":
                self.assertEqual(m.ngeom, canon_m.ngeom + 86)
                self.assertEqual(added_polymer, 0)
            else:
                self.assertGreater(added_polymer, 0)
                self.assertEqual(m.ngeom, canon_m.ngeom + 86 + added_polymer)

    def test_compose_anthro_scene_with_tote_and_write_composed_xml_portability(self) -> None:
        canon_m = mujoco.MjModel.from_xml_path(str(DEFAULT_PHYSICS_XML))

        custom_tote_pos = (0.12, -0.55, 0.03)
        spec = build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_tote=True,
            tote_pos=custom_tote_pos,
        )
        m = spec.compile()
        d = mujoco.MjData(m)
        mujoco.mj_fwdPosition(m, d)
        self.assertEqual(m.nbody, 105)
        self.assertEqual(m.nu, 416)
        self.assertGreaterEqual(m.body("tote_calibration_tote").id, 1)
        np.testing.assert_allclose(
            d.body("tote_calibration_tote").xpos,
            custom_tote_pos,
            atol=1e-9,
            rtol=0.0,
        )

        # Verify lod0 and lod2 compile cleanly with full visual mesh counts.
        for lod_name in ("lod0", "lod2"):
            lod_m = build_anthro_visual_spec(lod=lod_name, covering="none").compile()
            self.assertEqual(lod_m.nbody, 104, lod_name)
            self.assertEqual(lod_m.nu, 416, lod_name)
            self.assertEqual(lod_m.ngeom, canon_m.ngeom + 86, lod_name)

        # Verify include_floor=False + strip_freejoint=True removes floor and freejoint.
        tt_m = build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_floor=False,
            strip_freejoint=True,
        ).compile()
        with self.assertRaises(KeyError):
            tt_m.geom("floor")
        self.assertEqual(tt_m.njnt, 122)
        self.assertEqual(tt_m.nq, 122)
        self.assertEqual(tt_m.nv, 122)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_xml = Path(tmpdir) / "composed_anthro.xml"
            written = write_composed_xml(
                out_xml,
                lod="lod1",
                covering="printed_polymer",
                include_tote=True,
                pelvis_weld_stand=True,
            )
            self.assertEqual(written, out_xml.resolve())
            self.assertTrue(written.is_file())
            assets_dir = written.parent / "assets"
            self.assertTrue(assets_dir.is_dir())
            self.assertTrue(any(assets_dir.glob("*.obj")))
            self.assertTrue((assets_dir / "tote_basecolor.png").is_file())

            xml_text = written.read_text(encoding="utf-8")
            self.assertTrue(xml_text.isascii())
            self.assertIsNone(FORBIDDEN_PATH_RE.search(xml_text))

            loaded_m = mujoco.MjModel.from_xml_path(str(written))
            loaded_d = mujoco.MjData(loaded_m)
            self.assertEqual(loaded_m.nbody, 105)
            self.assertEqual(loaded_m.nu, 416)
            self.assertEqual(loaded_m.neq, canon_m.neq + 1)
            loaded_d.ctrl[:] = 0.05
            for _ in range(5):
                mujoco.mj_step(loaded_m, loaded_d)
            self.assertTrue(np.all(np.isfinite(loaded_d.qpos)))
            self.assertTrue(np.all(np.isfinite(loaded_d.qvel)))

    def test_workbench_table_and_calibration_vial_compile_and_step(self) -> None:
        wb_m = mujoco.MjModel.from_xml_path(str(WORKBENCH_XML_PATH))
        wb_d = mujoco.MjData(wb_m)
        self.assertEqual(wb_m.nbody, 2)
        self.assertEqual(wb_m.njnt, 0)
        self.assertAlmostEqual(float(np.sum(wb_m.body_mass)), 24.0, places=2)
        for sname in ("tabletop_surface_site", "tote_zone_site", "prop_zone_site"):
            self.assertEqual(int(wb_m.site_group[wb_m.site(sname).id]), 4)
        mujoco.mj_forward(wb_m, wb_d)
        for _ in range(5):
            mujoco.mj_step(wb_m, wb_d)
        self.assertTrue(np.all(np.isfinite(wb_d.xpos)))

        vial_m = mujoco.MjModel.from_xml_path(str(VIAL_XML_PATH))
        vial_d = mujoco.MjData(vial_m)
        self.assertEqual(vial_m.nbody, 2)
        self.assertEqual(vial_m.njnt, 0)
        self.assertAlmostEqual(float(np.sum(vial_m.body_mass)), 0.220, places=3)
        for sname in ("grasp_grip_site", "cap_top_site"):
            self.assertEqual(int(vial_m.site_group[vial_m.site(sname).id]), 4)
        mujoco.mj_forward(vial_m, vial_d)
        for _ in range(5):
            mujoco.mj_step(vial_m, vial_d)
        self.assertTrue(np.all(np.isfinite(vial_d.xpos)))

    def test_compose_all_five_coverings_hands_unobscured_keyframe_and_clamped_tendons(
        self,
    ) -> None:
        import json

        coverings_spec = json.loads(DEFAULT_COVERINGS_JSON.read_text(encoding="utf-8"))
        self.assertEqual(set(COVERING_MODES), set(coverings_spec["coverings"].keys()))

        canon_m = mujoco.MjModel.from_xml_path(str(DEFAULT_PHYSICS_XML))
        canon_d = mujoco.MjData(canon_m)
        mujoco.mj_fwdPosition(canon_m, canon_d)
        canon_names = {
            mujoco.mj_id2name(canon_m, mujoco.mjtObj.mjOBJ_GEOM, gid)
            for gid in range(canon_m.ngeom)
        }

        hand_body_prefixes = (
            "lunate_",
            "scaphoid_",
            "pisiform_",
            "triquetrum_",
            "capitate_",
            "trapezium_",
            "trapezoid_",
            "hamate_",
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

        for covering in COVERING_MODES:
            spec = build_anthro_visual_spec(
                lod="lod1",
                covering=covering,
                hair_pigment="auburn_copper",
                iris_pigment="emerald_green",
            )
            m = spec.compile()
            d = mujoco.MjData(m)

            # Canonical physics, mass, actuators, and tendon count remain identical.
            self.assertEqual(m.nbody, 104, covering)
            self.assertEqual(m.nu, 416, covering)
            self.assertEqual(m.nq, canon_m.nq, covering)
            self.assertEqual(m.nv, canon_m.nv, covering)
            self.assertEqual(m.ntendon, canon_m.ntendon, covering)
            np.testing.assert_allclose(m.body_mass, canon_m.body_mass, atol=1e-9, rtol=0.0)

            # Upstream myoarm tendon alpha (41.0) is clamped <= 1.0 in composed spec.
            self.assertLessEqual(float(np.max(m.tendon_rgba[:, 3])), 1.0, covering)
            self.assertGreaterEqual(float(np.min(m.tendon_rgba)), 0.0, covering)

            # Grounded stand_neutral keyframe exists and places pelvis at standing height.
            self.assertGreaterEqual(m.nkey, 1, covering)
            self.assertEqual(
                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, 0),
                "stand_neutral",
                covering,
            )
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_fwdPosition(m, d)
            self.assertAlmostEqual(float(d.body("pelvis").xpos[2]), 0.9455, delta=0.002)

            # Every added geom is strictly non-colliding group="2", and no covering
            # geom attaches to any hand/wrist/finger body (hands_unobscured: true).
            extra_covering = 0
            for gid in range(m.ngeom):
                gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)
                if gname in canon_names:
                    continue
                self.assertEqual(int(m.geom_group[gid]), 2, gname)
                self.assertEqual(int(m.geom_contype[gid]), 0, gname)
                self.assertEqual(int(m.geom_conaffinity[gid]), 0, gname)
                if gname and not gname.endswith("_visual"):
                    extra_covering += 1
                    bname = mujoco.mj_id2name(
                        m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gid])
                    )
                    self.assertFalse(
                        bname.startswith(hand_body_prefixes),
                        f"Covering geom {gname} attached to hand body {bname} ({covering})",
                    )

            if covering == "none":
                self.assertEqual(extra_covering, 0)
            else:
                self.assertGreater(extra_covering, 0, covering)

            if covering == "bioprinted_skin":
                for expected_geom in (
                    "ulna_r_skin_cuff",
                    "ulna_l_skin_cuff",
                    "head_anagen_hair_crown",
                    "head_iris_r",
                    "head_iris_l",
                    "torso_arterial_thoracic",
                    "torso_venous_thoracic",
                ):
                    self.assertGreaterEqual(m.geom(expected_geom).id, 0)

        with self.assertRaises(ValueError):
            build_anthro_visual_spec(covering="invalid_covering")
        with self.assertRaises(ValueError):
            build_anthro_visual_spec(covering="bioprinted_skin", hair_pigment="neon_pink")
        with self.assertRaises(ValueError):
            build_anthro_visual_spec(covering="bioprinted_skin", iris_pigment="ultraviolet")

    def test_compose_workbench_waist_height_tote_and_grasp_prop_portability(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_xml = Path(tmpdir) / "workbench_scene.xml"
            written = write_composed_xml(
                out_xml,
                lod="lod1",
                covering="bioprinted_skin",
                hair_pigment=HAIR_PIGMENTS[0],
                iris_pigment=IRIS_PIGMENTS[0],
                include_workbench=True,
                include_tote=True,
                include_prop=True,
            )
            xml_text = written.read_text(encoding="utf-8")
            self.assertTrue(xml_text.isascii())
            self.assertIsNone(FORBIDDEN_PATH_RE.search(xml_text))
            self.assertNotIn(' 41"', xml_text)
            self.assertIn('name="stand_neutral"', xml_text)

            m = mujoco.MjModel.from_xml_path(str(written))
            d = mujoco.MjData(m)
            self.assertEqual(m.nbody, 107)
            self.assertEqual(m.nu, 416)
            self.assertLessEqual(float(np.max(m.tendon_rgba[:, 3])), 1.0)

            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_fwdPosition(m, d)
            self.assertAlmostEqual(
                float(d.body("tote_calibration_tote").xpos[2]),
                WORKBENCH_SURFACE_Z,
                places=4,
            )
            self.assertAlmostEqual(
                float(d.body("prop_calibration_vial").xpos[2]),
                WORKBENCH_SURFACE_Z,
                places=4,
            )
            self.assertAlmostEqual(
                float(d.body("workbench_workbench_table").xpos[2]),
                0.0,
                places=4,
            )
            # Tote orientation aligns with workbench_table so handles run left-to-right along X.
            np.testing.assert_allclose(
                d.body("tote_calibration_tote").xquat,
                d.body("workbench_workbench_table").xquat,
                atol=1e-6,
                rtol=0.0,
            )
            lh = d.site("tote_left_handle_site").xpos
            rh = d.site("tote_right_handle_site").xpos
            self.assertAlmostEqual(float(lh[1]), float(rh[1]), places=5)
            self.assertAlmostEqual(abs(float(rh[0] - lh[0])), 0.248, places=3)

    def test_dynamic_props_with_pelvis_weld_and_stand_keyframe(self) -> None:
        spec = build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=True,
            include_tote=True,
            include_prop=True,
            dynamic_props=True,
            pelvis_weld_stand=True,
        )
        m = spec.compile()
        d = mujoco.MjData(m)
        self.assertEqual(m.nq, 143)
        self.assertEqual(m.nv, 140)
        self.assertEqual(m.nu, 416)
        self.assertEqual(m.neq, 52)
        self.assertGreaterEqual(m.nkey, 1)

        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        self.assertAlmostEqual(float(d.body("pelvis").xpos[2]), 0.9455, delta=0.002)
        self.assertAlmostEqual(float(d.body("tote_calibration_tote").xpos[2]), WORKBENCH_SURFACE_Z, places=4)
        self.assertAlmostEqual(float(d.body("prop_calibration_vial").xpos[2]), WORKBENCH_SURFACE_Z, places=4)
        np.testing.assert_allclose(
            d.body("tote_calibration_tote").xquat,
            d.body("workbench_workbench_table").xquat,
            atol=1e-6,
            rtol=0.0,
        )

        d.ctrl[:] = 0.05
        for _ in range(50):
            mujoco.mj_step(m, d)
        self.assertTrue(np.all(np.isfinite(d.qpos)))
        self.assertTrue(np.all(np.isfinite(d.qvel)))
        self.assertAlmostEqual(float(d.body("prop_calibration_vial").xpos[2]), WORKBENCH_SURFACE_Z, delta=0.005)
        self.assertAlmostEqual(float(d.body("tote_calibration_tote").xpos[2]), WORKBENCH_SURFACE_Z, delta=0.005)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_xml = Path(tmpdir) / "dyn_workbench.xml"
            written = write_composed_xml(
                out_xml,
                lod="lod1",
                covering="none",
                include_workbench=True,
                include_tote=True,
                include_prop=True,
                dynamic_props=True,
                pelvis_weld_stand=True,
            )
            loaded_m = mujoco.MjModel.from_xml_path(str(written))
            self.assertEqual(loaded_m.nq, 143)
            self.assertEqual(loaded_m.nv, 140)

    def test_workbench_reach_ik_71dof_fista_qp_and_exploratory_harness(self) -> None:
        from tools.anthro import workbench_reach_qp as wqp

        topo = wqp.build_coupling_topology()
        self.assertEqual(topo.n_ind, 71)
        self.assertEqual(len(topo.couplings), 51)

        reach = wqp.run_workbench_reach_benchmark(steps=260, frame_skip=5)
        self.assertTrue(reach["simulation_only"])
        self.assertFalse(reach["physical_operation_authorized"])
        self.assertFalse(reach["manufacturing_release"])
        self.assertTrue(reach["nan_free"])
        self.assertLess(reach["ik_target_error_mm"], 1.0)
        self.assertLess(reach["ik_coupling_residual_rad"], 1e-12)
        self.assertEqual(reach["ik_tabletop_penetrations"], 0)
        self.assertEqual(reach["tabletop_penetrations"], 0)
        self.assertLessEqual(reach["closed_loop_wrist_error_mm"], 10.0)
        self.assertGreater(reach["min_hand_clearance_mm"], 0.0)
        self.assertTrue(reach["vial_upright"])
        self.assertEqual(reach["hand_vial_contact_samples"], 0)
        self.assertLess(reach["vial_displacement_mm"], 1.0)
        self.assertTrue(reach["tote_upright"])
        self.assertEqual(reach["hand_tote_contact_samples"], 0)

        # Right-hand reach toward aligned calibration_tote handle and short-step clearance.
        reach_r = wqp.run_workbench_reach_benchmark(
            steps=300, frame_skip=5, hand_side="r"
        )
        self.assertTrue(reach_r["nan_free"])
        self.assertLess(reach_r["ik_target_error_mm"], 1.0)
        self.assertEqual(reach_r["tabletop_penetrations"], 0)
        self.assertLessEqual(reach_r["closed_loop_wrist_error_mm"], 10.0)
        self.assertGreater(reach_r["min_hand_clearance_mm"], 0.0)
        self.assertTrue(reach_r["vial_upright"])
        self.assertEqual(reach_r["hand_vial_contact_samples"], 0)
        self.assertTrue(reach_r["tote_upright"])
        self.assertEqual(reach_r["hand_tote_contact_samples"], 0)
        self.assertLess(reach_r["tote_displacement_mm"], 1.0)

        reach_short = wqp.run_workbench_reach_benchmark(
            steps=100, frame_skip=5, hand_side="l", min_ramp_s=0.5
        )
        self.assertTrue(reach_short["nan_free"])
        self.assertEqual(reach_short["tabletop_penetrations"], 0)
        self.assertGreater(reach_short["min_hand_clearance_mm"], 0.0)
        self.assertTrue(reach_short["vial_upright"])
        self.assertEqual(reach_short["hand_vial_contact_samples"], 0)
        self.assertLess(reach_short["vial_displacement_mm"], 1.0)

        # Bimanual coupling-aware IK reaches both vial and tote handle with 0 penetrations.
        bi_spec = build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=True,
            include_tote=True,
            include_prop=True,
            dynamic_props=True,
            pelvis_weld_stand=True,
        )
        bi_m = bi_spec.compile()
        bi_d = mujoco.MjData(bi_m)
        mujoco.mj_resetDataKeyframe(bi_m, bi_d, 0)
        mujoco.mj_forward(bi_m, bi_d)
        q_stand_bi = bi_d.qpos[: wqp.ANTHRO_NQ].copy()
        bi_ik = wqp.solve_coupling_aware_ik(
            bi_m,
            topo,
            {
                "lunate_l": bi_d.site("prop_cap_top_site").xpos + np.array([0.0, 0.08, 0.11]),
                "lunate_r": bi_d.site("tote_left_handle_site").xpos + np.array([0.0, 0.08, 0.11]),
            },
            tabletop_z=WORKBENCH_SURFACE_Z,
            clearance_margin_m=0.045,
        )
        self.assertTrue(bi_ik["converged"])
        self.assertLess(bi_ik["max_target_error_mm"], 1.0)
        self.assertLess(bi_ik["coupling_residual_rad"], 1e-12)
        self.assertEqual(bi_ik["tabletop_penetrations"], 0)

        # Lifted transit waypoint and Bezier interpolation preserve couplings,
        # endpoints, retraction lift symmetry, and full dynamic-props qpos slicing.
        q_via_bi = wqp.build_lifted_transit_waypoint(topo, q_stand_bi, bi_ik["qpos"])
        q_via_retract = wqp.build_lifted_transit_waypoint(topo, bi_ik["qpos"], q_stand_bi)
        self.assertLess(topo.max_coupling_residual(q_via_bi), 1e-12)
        self.assertLess(topo.max_coupling_residual(q_via_retract), 1e-12)
        for lift_jnt in ("shoulder_elv_l", "shoulder_elv_r", "elbow_flexion_l", "elbow_flexion_r"):
            qa = int(topo.ind_qposadr[topo.name_to_ind[lift_jnt]])
            mid_val = 0.5 * (float(q_stand_bi[qa]) + float(bi_ik["qpos"][qa]))
            self.assertGreaterEqual(float(q_via_bi[qa]), mid_val - 1e-12, lift_jnt)
            self.assertGreaterEqual(float(q_via_retract[qa]), mid_val - 1e-12, lift_jnt)
            self.assertAlmostEqual(float(q_via_bi[qa]), float(q_via_retract[qa]), places=12)
        q0_check, qd0_check = wqp.interpolate_coupled_transit_pose_and_vel(
            topo, q_stand_bi, q_via_bi, bi_ik["qpos"], 0.0, 0.0
        )
        qmid_check, _ = wqp.interpolate_coupled_transit_pose_and_vel(
            topo, q_stand_bi, q_via_bi, bi_ik["qpos"], 0.5, 1.0
        )
        q1_check, qd1_check = wqp.interpolate_coupled_transit_pose_and_vel(
            topo, q_stand_bi, q_via_bi, bi_ik["qpos"], 1.0, 0.0
        )
        self.assertLess(topo.max_coupling_residual(qmid_check), 1e-12)
        np.testing.assert_allclose(q0_check, topo.apply_couplings(q_stand_bi), atol=1e-12)
        np.testing.assert_allclose(q1_check, topo.apply_couplings(bi_ik["qpos"]), atol=1e-12)
        np.testing.assert_allclose(qd0_check, 0.0, atol=1e-12)
        np.testing.assert_allclose(qd1_check, 0.0, atol=1e-12)
        # Full 143-DOF dynamic_props qpos slices cleanly without broadcast errors.
        q_dyn_tr, qd_dyn_tr = wqp.interpolate_coupled_transit_pose_and_vel(
            topo, bi_d.qpos, q_via_bi, bi_ik["qpos"], 0.5, 1.0
        )
        q_dyn_lin, qd_dyn_lin = wqp.interpolate_coupled_pose_and_vel(
            topo, bi_d.qpos, bi_ik["qpos"], 0.5, 1.0
        )
        self.assertEqual(q_dyn_tr.shape, (wqp.ANTHRO_NQ,))
        self.assertEqual(qd_dyn_tr.shape, (wqp.ANTHRO_NV,))
        self.assertEqual(q_dyn_lin.shape, (wqp.ANTHRO_NQ,))
        self.assertEqual(qd_dyn_lin.shape, (wqp.ANTHRO_NV,))
        self.assertLess(topo.max_coupling_residual(q_dyn_tr), 1e-12)
        self.assertLess(topo.max_coupling_residual(q_dyn_lin), 1e-12)
        with self.assertRaises(ValueError):
            wqp.build_lifted_transit_waypoint(topo, q_stand_bi, bi_ik["qpos"], lift_lead=1.5)
        with self.assertRaises(ValueError):
            wqp.build_lifted_transit_waypoint(topo, q_stand_bi, bi_ik["qpos"], trunk_lag=-0.1)
        with self.assertRaises(ValueError):
            wqp.run_workbench_manipulation_harness(hover_steps=0)

        # Tabletop footprint check accounts for geom XY half-extents near table edge.
        edge_geoms = wqp.collect_hand_collision_geoms(bi_m, ("distph4_l",))
        self.assertGreater(len(edge_geoms), 0)
        edge_gid = edge_geoms[0][0]
        edge_pos = bi_d.geom_xpos[edge_gid].copy()
        _, edge_dy, _ = wqp._geom_world_half_extents(bi_m, bi_d, edge_gid)
        self.assertGreater(edge_dy, 0.0)
        edge_clr = wqp.compute_hand_tabletop_clearance(
            bi_m,
            bi_d,
            tabletop_z=WORKBENCH_SURFACE_Z,
            hand_geoms=edge_geoms,
            only_over_table=True,
            table_x_bounds=(float(edge_pos[0]) - 0.5, float(edge_pos[0]) + 0.5),
            table_y_bounds=(
                float(edge_pos[1]) - 0.5,
                float(edge_pos[1]) - 0.5 * edge_dy,
            ),
        )
        self.assertEqual(edge_clr["evaluated_geom_count"], 1)

        # Verify contact counter detects genuine hand-vial overlap (non-vacuous 0-contact gate).
        bi_d.qpos[: wqp.ANTHRO_NQ] = bi_ik["qpos"]
        mujoco.mj_forward(bi_m, bi_d)
        all_hand_ids = {
            int(bi_m.body(b).id)
            for b in (wqp.HAND_COLLISION_BODIES_L + wqp.HAND_COLLISION_BODIES_R)
        }
        vial_ids = {int(bi_m.body("prop_calibration_vial").id)}
        self.assertGreater(
            wqp._count_body_contacts(bi_m, bi_d, all_hand_ids, vial_ids), 0
        )

        harness = wqp.run_workbench_manipulation_harness(
            hover_steps=60, pregrasp_steps=70, pinch_steps=60, frame_skip=5
        )
        self.assertTrue(harness["simulation_only"])
        self.assertFalse(harness["physical_operation_authorized"])
        self.assertFalse(harness["manufacturing_release"])
        self.assertTrue(harness["nan_free"])
        self.assertTrue(harness["vial_upright"])
        self.assertEqual(len(harness["phases"]), 3)
        self.assertEqual(harness["phases"][0]["phase"], "hover")
        self.assertTrue(harness["phases"][0]["vial_upright"])
        self.assertEqual(harness["phases"][0]["hand_vial_contact_samples"], 0)
        self.assertLess(harness["phases"][0]["vial_displacement_mm"], 1.0)
        self.assertEqual(
            sum(p["hand_vial_contact_samples"] for p in harness["phases"]),
            harness["total_hand_vial_contact_samples"],
        )
        for phase in harness["phases"]:
            self.assertLess(phase["ik_target_error_mm"], 1.0, phase["phase"])
            self.assertLess(phase["ik_coupling_residual_rad"], 1e-12, phase["phase"])
            self.assertEqual(phase["ik_tabletop_penetrations"], 0, phase["phase"])
            self.assertEqual(phase["tabletop_penetrations"], 0, phase["phase"])


    def test_m14_cli_backward_compatibility_and_strict_json(self) -> None:
        from tools.anthro import workbench_reach_qp as wqp

        with (
            mock.patch.object(
                wqp, "run_workbench_reach_benchmark", return_value={"kind": "reach"}
            ) as reach,
            mock.patch.object(
                wqp, "run_workbench_manipulation_harness", return_value={"kind": "legacy"}
            ) as legacy,
            mock.patch.object(
                wqp, "run_workbench_pick_place_harness", return_value={"kind": "m14"}
            ) as pick_place,
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(wqp.main([]), 0)
            payload = json.loads(output.getvalue())
            self.assertEqual(
                set(payload), {"reach_benchmark", "manipulation_harness"}
            )
            self.assertEqual(payload["reach_benchmark"], {"kind": "reach"})
            self.assertEqual(payload["manipulation_harness"], {"kind": "legacy"})
            reach.assert_called_once_with(steps=300)
            legacy.assert_called_once_with()
            pick_place.assert_not_called()

        with (
            mock.patch.object(wqp, "run_workbench_reach_benchmark") as reach,
            mock.patch.object(wqp, "run_workbench_manipulation_harness") as legacy,
            mock.patch.object(
                wqp,
                "run_workbench_pick_place_harness",
                return_value={"schema": wqp.PICK_PLACE_SCHEMA},
            ) as pick_place,
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(wqp.main(["--mode", "pick_place"]), 0)
            self.assertEqual(
                json.loads(output.getvalue())["schema"], wqp.PICK_PLACE_SCHEMA
            )
            pick_place.assert_called_once_with()
            reach.assert_not_called()
            legacy.assert_not_called()

        with mock.patch.object(
            wqp,
            "run_workbench_pick_place_harness",
            return_value={"invalid": float("nan")},
        ):
            with self.assertRaises(ValueError):
                wqp.main(["--mode", "pick_place"])

    def test_m14_frozen_targets_and_typed_grasp_dwell(self) -> None:
        from tools.anthro import workbench_reach_qp as wqp

        vial = np.array([0.175, -0.400, 0.800])
        cap = np.array([0.175, -0.400, 0.940])
        grip = np.array([0.175, -0.400, 0.866])
        zone = np.array([0.155, -0.460, 0.803])
        targets_a = wqp.build_pick_place_targets(vial, cap, grip, zone)
        targets_b = wqp.build_pick_place_targets(vial, cap, grip, zone)
        self.assertEqual(
            wqp.PICK_PLACE_PHASE_NAMES,
            ("hover", "pre_grasp", "pinch_close", "lift", "hold", "transport", "place"),
        )
        for name in targets_a:
            np.testing.assert_array_equal(targets_a[name], targets_b[name])
        np.testing.assert_allclose(targets_a["place_object"], [0.155, -0.460, 0.800])
        self.assertAlmostEqual(
            float(np.linalg.norm(targets_a["place_object"][:2] - vial[:2])),
            0.0632455532,
            places=9,
        )
        vial[:] = 9.0
        zone[:] = -9.0
        np.testing.assert_allclose(targets_a["place_object"], [0.155, -0.460, 0.800])
        with self.assertRaises(ValueError):
            wqp.build_pick_place_targets(cap, cap, grip, zone, lift_height_m=0.0)

        def sample(thumb=0.0, index=0.0, other=0, right=0, finite=True):
            return wqp.PinchContactSample(
                thumb_normal_force_n=thumb,
                index_normal_force_n=index,
                other_left_hand_contacts=other,
                right_hand_contacts=right,
                finite=finite,
            )

        self.assertFalse(wqp.evaluate_grasp_dwell([sample()] * 6)["acquired"])
        self.assertFalse(
            wqp.evaluate_grasp_dwell([sample(other=3)] * 6)["acquired"]
        )
        self.assertFalse(
            wqp.evaluate_grasp_dwell([sample(right=2)] * 6)["acquired"]
        )
        self.assertFalse(
            wqp.evaluate_grasp_dwell([sample(thumb=2.0)] * 6)["acquired"]
        )
        self.assertFalse(
            wqp.evaluate_grasp_dwell([sample(index=2.0)] * 6)["acquired"]
        )
        self.assertFalse(
            wqp.evaluate_grasp_dwell([sample(2.0, 2.0)] * 4)["acquired"]
        )
        genuine = wqp.evaluate_grasp_dwell([sample(2.0, 2.0)] * 5)
        self.assertTrue(genuine["acquired"])
        self.assertEqual(genuine["qualified_substeps"], 5)
        self.assertEqual(genuine["end_consecutive_qualified_substeps"], 5)

        reset = wqp.evaluate_grasp_dwell(
            [sample(2.0, 2.0)] * 5 + [sample()] + [sample(2.0, 2.0)] * 4
        )
        self.assertFalse(reset["acquired"])
        self.assertEqual(reset["max_consecutive_qualified_substeps"], 5)
        self.assertEqual(reset["actual_substeps"], 10)
        self.assertEqual(reset["qualified_substeps"], 9)
        self.assertFalse(
            wqp.evaluate_grasp_dwell([sample(1e-6, 1e-6)] * 8)["acquired"]
        )
        self.assertFalse(
            wqp.evaluate_grasp_dwell([sample(float("nan"), 2.0)] * 8)["acquired"]
        )
        self.assertFalse(
            wqp.evaluate_grasp_dwell([sample(2.0, 2.0, finite=False)] * 8)[
                "acquired"
            ]
        )
        table_only = wqp.PickPlaceContactSnapshot(
            vial_table=(
                wqp.TypedBodyContact(
                    "prop_calibration_vial",
                    "workbench_workbench_table",
                    "prop_vial_lower_col",
                    "workbench_top_col",
                    5.0,
                ),
            )
        )
        self.assertFalse(
            wqp.evaluate_grasp_dwell([table_only.pinch_sample()] * 8)["acquired"]
        )
        with self.assertRaises(ValueError):
            wqp.evaluate_grasp_dwell([], required_dwell_substeps=0)

    def test_m14_metric_helpers_invalid_inputs_and_failure_gates(self) -> None:
        from tools.anthro import workbench_reach_qp as wqp

        thresholds = {
            "min_grasp_retention_ratio": 0.70,
            "max_wrist_relative_slip_m": 0.035,
            "max_place_horizontal_error_m": 0.030,
            "max_place_base_height_error_m": 0.010,
            "min_upright_cosine": 0.95,
            "max_settling_speed_mps": 0.025,
            "settle_dwell_substeps": 2,
        }
        ratio_pass_end_lost = wqp.grasp_phase_failure_reasons(
            "lift",
            {
                "grasp_retention_ratio": 1.0,
                "end_grasp_retained": False,
                "max_wrist_relative_slip_mm": 0.0,
            },
            thresholds,
        )
        self.assertIn("lift_grasp_not_retained_at_end", ratio_pass_end_lost)
        self.assertNotIn(
            "lift_grasp_retention_below_threshold", ratio_pass_end_lost
        )

        slip = wqp.compute_wrist_relative_slip_metrics(
            [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]], [0.0, 0.0, 0.0]
        )
        self.assertEqual(slip["actual_substeps"], 2)
        self.assertEqual(slip["max_wrist_relative_slip_mm"], 1.0)

        # Wrist-local offset is invariant to pure wrist rotation and measures
        # exact local translation under rotated wrist frames.
        r_id = np.eye(3, dtype=np.float64)
        r_rot90 = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        local_ref = np.array([-0.08, -0.10, 0.09], dtype=np.float64)
        wrist_p = np.array([0.25, -0.39, 0.95], dtype=np.float64)
        off_0 = wqp.compute_wrist_local_offset(wrist_p + r_id @ local_ref, wrist_p, r_id)
        off_rot = wqp.compute_wrist_local_offset(
            wrist_p + r_rot90 @ local_ref, wrist_p, r_rot90.reshape(9)
        )
        rot_slip = wqp.compute_wrist_relative_slip_metrics([off_0, off_rot], off_0)
        self.assertAlmostEqual(rot_slip["max_wrist_relative_slip_mm"], 0.0, places=6)
        local_shifted = local_ref + np.array([0.0125, 0.0, 0.0], dtype=np.float64)
        off_shift = wqp.compute_wrist_local_offset(
            wrist_p + r_rot90 @ local_shifted, wrist_p, r_rot90
        )
        shift_slip = wqp.compute_wrist_relative_slip_metrics([off_0, off_shift], off_0)
        self.assertAlmostEqual(shift_slip["max_wrist_relative_slip_mm"], 12.5, places=4)
        lift = wqp.compute_lift_metrics(
            [[0.175, -0.4, 0.8], [0.175, -0.4, 0.84], [0.175, -0.4, 0.88]],
            initial_base_z_m=0.8,
            tabletop_z_m=0.8,
            clear_height_m=0.04,
        )
        self.assertEqual(lift["initial_height_gain_mm"], 0.0)
        self.assertEqual(lift["max_height_gain_mm"], 80.0)
        self.assertEqual(lift["end_height_gain_mm"], 80.0)
        self.assertTrue(lift["end_clear_of_table"])
        hold = wqp.compute_hold_metrics(
            [[0.0, 0.0, 0.8], [0.001, 0.0, 0.8], [0.001, 0.0, 0.8]],
            dt_s=0.01,
        )
        self.assertEqual(hold["end_hold_drift_mm"], 1.0)
        self.assertAlmostEqual(hold["max_object_speed_mps"], 0.1)
        self.assertEqual(hold["end_object_speed_mps"], 0.0)
        transport = wqp.compute_transport_metrics(
            [[0.0, 0.0, 0.9], [0.01, 0.0, 0.88]],
            target_position=[0.0, 0.0, 0.88],
            tote_positions=[[0.0, 0.0, 0.8], [0.002, 0.0, 0.8]],
            initial_tote_position=[0.0, 0.0, 0.8],
        )
        self.assertEqual(transport["end_target_error_mm"], 10.0)
        self.assertEqual(transport["end_tote_displacement_mm"], 2.0)

        target = [0.155, -0.460, 0.800]
        positions = [target, target, target, target]
        placement = wqp.compute_placement_metrics(
            positions,
            [1.0, 1.0, 1.0, 1.0],
            [True, True, True, True],
            [False, True, True, True],
            place_target=target,
            dt_s=0.01,
            max_settling_speed_mps=0.025,
            required_settle_dwell_substeps=2,
        )
        self.assertEqual(placement["final_horizontal_error_mm"], 0.0)
        self.assertEqual(placement["final_base_height_error_mm"], 0.0)
        self.assertEqual(placement["upright_cosine"], 1.0)
        self.assertTrue(placement["table_supported"])
        self.assertTrue(placement["hand_released"])
        self.assertEqual(placement["hand_release_dwell_substeps"], 3)
        self.assertEqual(placement["settled_dwell_substeps"], 3)
        self.assertTrue(placement["settled"])
        self.assertEqual(wqp.placement_failure_reasons(placement, thresholds), [])

        bad_placement = wqp.compute_placement_metrics(
            positions,
            [1.0, 1.0, 1.0, 0.5],
            [True, True, True, False],
            [False, True, True, False],
            place_target=target,
            dt_s=0.01,
            max_settling_speed_mps=0.025,
            required_settle_dwell_substeps=2,
        )
        bad_reasons = wqp.placement_failure_reasons(bad_placement, thresholds)
        self.assertIn("place_upright_cosine_below_threshold", bad_reasons)
        self.assertIn("place_table_support_not_confirmed", bad_reasons)
        self.assertIn("place_hand_release_not_confirmed", bad_reasons)
        self.assertIn("place_settle_dwell_below_threshold", bad_reasons)

        invalid_lift = wqp.compute_lift_metrics(
            [[float("nan"), 0.0, 0.8]],
            initial_base_z_m=0.8,
            tabletop_z_m=0.8,
            clear_height_m=0.04,
        )
        self.assertIsNone(invalid_lift["end_height_gain_mm"])
        self.assertIsNone(invalid_lift["end_clear_of_table"])
        invalid_slip = wqp.compute_wrist_relative_slip_metrics(
            [[float("inf"), 0.0, 0.0]], [0.0, 0.0, 0.0]
        )
        self.assertIsNone(invalid_slip["max_wrist_relative_slip_mm"])
        invalid_place = wqp.compute_placement_metrics(
            [[float("nan"), 0.0, 0.8]],
            [1.0],
            [True],
            [True],
            place_target=target,
            dt_s=0.01,
            max_settling_speed_mps=0.025,
            required_settle_dwell_substeps=2,
        )
        self.assertIsNone(invalid_place["settled"])
        self.assertIsNone(invalid_place["settled_dwell_substeps"])
        self.assertEqual(
            wqp.placement_failure_reasons(invalid_place, thresholds),
            ["placement_metrics_unavailable"],
        )
        json.dumps(
            {
                "lift": invalid_lift,
                "slip": invalid_slip,
                "place": invalid_place,
                "grasp": wqp.evaluate_grasp_dwell([]),
            },
            allow_nan=False,
        )

        arrays = {
            name: np.zeros(3)
            for name in ("qpos", "qvel", "act", "qacc", "actuator_force", "ctrl")
        }
        fake_data = SimpleNamespace(**arrays)
        self.assertTrue(wqp.pick_place_state_is_finite(fake_data))
        fake_data.qacc[0] = float("nan")
        self.assertFalse(wqp.pick_place_state_is_finite(fake_data))

    def test_m14_real_bounded_pick_place_rollout_and_fail_closed_contract(self) -> None:
        from tools.anthro import workbench_reach_qp as wqp

        report = wqp.run_workbench_pick_place_harness()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["schema"], wqp.PICK_PLACE_SCHEMA)
        self.assertTrue(report["simulation_only"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["manufacturing_release"])
        self.assertTrue(report["nan_free"])
        self.assertEqual(report["phase_order"], list(wqp.PICK_PLACE_PHASE_NAMES))
        self.assertEqual(len(report["phases"]), 7)
        self.assertEqual(
            [phase["phase"] for phase in report["phases"]],
            list(wqp.PICK_PLACE_PHASE_NAMES),
        )
        self.assertEqual(report["fixed_place_target_m"], [0.155, -0.46, 0.8])
        self.assertIn("not a payload-qualified grip-force", report["contact_policy"][
            "normal_force_semantics"
        ])
        self.assertEqual(
            report["actual_steps"],
            sum(phase["actual_steps"] for phase in report["phases"]),
        )
        self.assertEqual(
            report["actual_substeps"],
            sum(phase["actual_substeps"] for phase in report["phases"]),
        )

        for phase in report["phases"]:
            self.assertEqual(phase["requested_substeps"], phase["requested_steps"] * 5)
            self.assertLessEqual(phase["metric_substeps"], phase["actual_substeps"])
            self.assertEqual(
                phase["metrics"]["grasp"]["actual_substeps"],
                phase["metric_substeps"],
            )
            self.assertEqual(
                phase["contact_evidence"]["actual_substeps"],
                phase["metric_substeps"],
            )
            if phase["metric_substeps"]:
                expected_ratio = (
                    phase["metrics"]["grasp"]["qualified_substeps"]
                    / phase["metric_substeps"]
                )
                self.assertAlmostEqual(
                    phase["metrics"]["grasp_retention_ratio"], expected_ratio, places=6
                )
            else:
                self.assertIsNone(phase["metrics"]["grasp_retention_ratio"])
            if phase["status"] == "completed":
                self.assertEqual(phase["actual_steps"], phase["requested_steps"])
                self.assertEqual(phase["actual_substeps"], phase["requested_substeps"])
            elif phase["status"] == "skipped":
                self.assertEqual(phase["actual_steps"], 0)
                self.assertEqual(phase["actual_substeps"], 0)
                self.assertIsNone(phase["object_start_upright_cosine"])
                self.assertIsNone(phase["object_end_upright_cosine"])
            if phase["phase"] == "place" and phase["place_segments"] is not None:
                segments = phase["place_segments"]
                self.assertEqual(
                    sum(segment["requested_steps"] for segment in segments.values()),
                    phase["requested_steps"],
                )
                self.assertEqual(
                    sum(segment["actual_steps"] for segment in segments.values()),
                    phase["actual_steps"],
                )

        # (A) Default 7-phase dynamic rollout must acquire the opposing pinch,
        # complete all 7 phases without hand/table penetration, and satisfy all gates.
        self.assertTrue(report["summary"]["grasp_acquired"])
        self.assertGreaterEqual(report["summary"]["pinch_max_dwell_substeps"], 5)
        self.assertTrue(report["completed"])
        self.assertTrue(report["passed"])
        self.assertIsNone(report["failure_reason"])
        self.assertEqual(report["failure_reasons"], [])
        self.assertEqual(report["actual_steps"], 900)
        self.assertEqual(report["actual_substeps"], 4500)
        self.assertEqual(
            [phase["status"] for phase in report["phases"]],
            ["completed"] * 7,
        )
        for phase in report["phases"]:
            self.assertEqual(phase["hand_table"]["penetration_substeps"], 0)
        self.assertGreaterEqual(report["summary"]["lift_end_height_gain_mm"], 48.0)
        self.assertTrue(report["phases"][3]["metrics"]["end_clear_of_table"])
        for idx in (3, 4, 5):
            phase_m = report["phases"][idx]["metrics"]
            self.assertGreaterEqual(phase_m["grasp_retention_ratio"], 0.70)
            self.assertTrue(phase_m["end_grasp_retained"])
            self.assertLessEqual(phase_m["max_wrist_relative_slip_mm"], 35.0)
        self.assertLessEqual(report["summary"]["hold_max_drift_mm"], 20.0)
        self.assertLessEqual(
            report["phases"][4]["metrics"]["max_object_speed_mps"], 0.15
        )
        self.assertLessEqual(
            report["phases"][4]["metrics"]["end_object_speed_mps"], 0.05
        )
        self.assertLessEqual(report["summary"]["transport_end_target_error_mm"], 45.0)
        self.assertLessEqual(
            report["summary"]["transport_max_tote_displacement_mm"], 10.0
        )
        self.assertLessEqual(report["summary"]["place_horizontal_error_mm"], 30.0)
        self.assertLessEqual(report["summary"]["place_base_height_error_mm"], 10.0)
        self.assertGreaterEqual(report["summary"]["place_upright_cosine"], 0.95)
        self.assertTrue(report["summary"]["place_table_supported"])
        self.assertTrue(report["summary"]["place_hand_released"])
        self.assertGreaterEqual(report["summary"]["place_settled_dwell_substeps"], 10)
        pinch = report["phases"][2]
        ik_errors = pinch["ik"]["target_errors_mm"]
        self.assertEqual(set(ik_errors), {"lunate_l", "distal_thumb_l", "distph2_l"})
        self.assertAlmostEqual(
            pinch["ik"]["target_error_mm"], max(ik_errors.values()), places=4
        )

        # (B) Fail-closed contract: truncated acquisition must skip lift..place
        # instead of fabricating grasp/lift/place success.
        failed = wqp.run_workbench_pick_place_harness(
            hover_steps=5, pre_grasp_steps=5, pinch_close_steps=1
        )
        json.dumps(failed, allow_nan=False)
        self.assertFalse(failed["summary"]["grasp_acquired"])
        self.assertFalse(failed["completed"])
        self.assertFalse(failed["passed"])
        self.assertIn("grasp_not_acquired", failed["failure_reasons"])
        self.assertEqual(
            [phase["status"] for phase in failed["phases"][:3]],
            ["completed", "completed", "completed"],
        )
        self.assertTrue(
            all(phase["status"] == "skipped" for phase in failed["phases"][3:])
        )
        self.assertTrue(
            all(
                phase["skip_reason"] == "grasp_not_acquired"
                for phase in failed["phases"][3:]
            )
        )
        self.assertIsNone(failed["summary"]["lift_end_height_gain_mm"])
        self.assertIsNone(failed["summary"]["place_horizontal_error_mm"])

    def test_m15_hardened_margins_perturbation_validation_and_gauntlet_contract(self) -> None:
        from tools.anthro import workbench_reach_qp as wqp

        # 0. CPU-deterministic MuJoCo C-BLAS helpers match dense linear algebra
        #    and keep solve_fista_box_qp independent of OpenBLAS SIMD kernels.
        rng = np.random.default_rng(15)
        mat_a = rng.standard_normal((6, 9))
        mat_b = rng.standard_normal((9, 4))
        vec_x = rng.standard_normal(9)
        vec_y = rng.standard_normal(6)
        self.assertTrue(np.allclose(wqp._det_matmat(mat_a, mat_b), mat_a @ mat_b, atol=1e-12))
        self.assertTrue(np.allclose(wqp._det_matmatt(mat_a, mat_a), mat_a @ mat_a.T, atol=1e-12))
        self.assertTrue(np.allclose(wqp._det_mattmat(mat_a, mat_a), mat_a.T @ mat_a, atol=1e-12))
        self.assertTrue(np.allclose(wqp._det_matvec(mat_a, vec_x), mat_a @ vec_x, atol=1e-12))
        self.assertTrue(np.allclose(wqp._det_mattvec(mat_a, vec_y), mat_a.T @ vec_y, atol=1e-12))
        self.assertAlmostEqual(wqp._det_dot(vec_x, vec_x), float(np.dot(vec_x, vec_x)), places=12)
        self.assertAlmostEqual(wqp._det_norm(vec_x), float(np.linalg.norm(vec_x)), places=12)
        self.assertTrue(
            np.allclose(wqp._det_row_norms(mat_a), np.linalg.norm(mat_a, axis=1), atol=1e-12)
        )
        spd = mat_a @ mat_a.T + np.eye(6)
        self.assertTrue(
            np.allclose(wqp._det_chol_solve(spd, vec_y), np.linalg.solve(spd, vec_y), atol=1e-12)
        )
        sol_1, info_1 = wqp.solve_fista_box_qp(mat_a, vec_y, max_iters=40)
        sol_2, info_2 = wqp.solve_fista_box_qp(mat_a, vec_y, max_iters=40)
        self.assertTrue(np.array_equal(sol_1, sol_2))
        self.assertEqual(info_1, info_2)

        # 1. Invalid perturbation inputs must raise ValueError cleanly.
        for bad_kwargs in (
            {"vial_mass_scale": 0.0},
            {"vial_mass_scale": -0.5},
            {"vial_mass_scale": float("nan")},
            {"vial_friction_scale": 0.0},
            {"vial_friction_scale": -1.0},
            {"vial_xy_offset_m": (float("nan"), 0.0)},
            {"vial_xy_offset_m": (0.01, 0.02, 0.03)},
        ):
            with self.assertRaises(ValueError):
                wqp._build_perturbed_pick_place_scene(**bad_kwargs)

        for bad_trials in (
            [{"name": "bad3", "vial_xy_offset_m": (0.01, 0.02, 0.03)}],
            [{"name": "bad1", "vial_xy_offset_m": (0.01,)}],
            ["not_a_dict"],
        ):
            with self.assertRaises(ValueError):
                wqp.run_workbench_pick_place_gauntlet(trials=bad_trials)

        # 2. Perturbed scene actually shifts vial XY, scales body mass, and scales friction.
        m_nom, d_nom, meta_nom = wqp._build_perturbed_pick_place_scene()
        m_pert, d_pert, meta_pert = wqp._build_perturbed_pick_place_scene(
            vial_xy_offset_m=(0.006, -0.004),
            vial_mass_scale=1.15,
            vial_friction_scale=0.90,
        )
        vial_nom = d_nom.body("prop_calibration_vial").xpos
        vial_pert = d_pert.body("prop_calibration_vial").xpos
        self.assertAlmostEqual(float(vial_pert[0] - vial_nom[0]), 0.006, places=5)
        self.assertAlmostEqual(float(vial_pert[1] - vial_nom[1]), -0.004, places=5)
        self.assertAlmostEqual(float(vial_pert[2]), float(vial_nom[2]), places=5)
        bid_nom = m_nom.body("prop_calibration_vial").id
        bid_pert = m_pert.body("prop_calibration_vial").id
        self.assertAlmostEqual(
            float(m_pert.body_mass[bid_pert]) / float(m_nom.body_mass[bid_nom]),
            1.15,
            places=5,
        )
        self.assertAlmostEqual(
            float(meta_pert["vial_slide_friction"]) / float(meta_nom["vial_slide_friction"]),
            0.90,
            places=5,
        )

        # 3. Passing deterministic perturbation subset (nominal + XY offset + high friction)
        #    also verifies hardened M14 nominal margins without weakening any gate.
        pass_trials = (
            {"name": "nominal"},
            {"name": "xy_plus_8_0", "vial_xy_offset_m": (0.008, 0.0)},
            {"name": "friction_high_1p05", "vial_friction_scale": 1.05},
        )
        pass_report = wqp.run_workbench_pick_place_gauntlet(trials=pass_trials)
        json.dumps(pass_report, allow_nan=False)
        self.assertEqual(pass_report["schema"], wqp.PICK_PLACE_GAUNTLET_SCHEMA)
        self.assertTrue(pass_report["simulation_only"])
        self.assertFalse(pass_report["physical_operation_authorized"])
        self.assertFalse(pass_report["manufacturing_release"])
        self.assertTrue(pass_report["nan_free"])
        self.assertTrue(pass_report["passed"])
        self.assertEqual(pass_report["total_trials"], 3)
        self.assertEqual(pass_report["passed_trials"], 3)
        self.assertEqual(pass_report["failed_trials"], 0)
        self.assertAlmostEqual(pass_report["pass_rate"], 1.0, places=6)
        self.assertEqual(pass_report["failure_reasons"], [])
        self.assertEqual(pass_report["worst_case"]["total_hand_table_penetration_substeps"], 0)

        nom_trial = pass_report["trials"][0]
        self.assertEqual(nom_trial["name"], "nominal")
        self.assertLess(nom_trial["max_wrist_relative_slip_mm"], 25.0)
        self.assertLess(nom_trial["summary"]["hold_max_drift_mm"], 15.0)
        self.assertLess(nom_trial["summary"]["transport_end_target_error_mm"], 25.0)
        self.assertLess(nom_trial["summary"]["place_horizontal_error_mm"], 25.0)

        # 4. Fail-closed gauntlet contract: any failing out-of-envelope trial forces
        #    passed=False with explicit trial-prefixed failure reasons. (Milestone 16's
        #    closed-loop reactive grasp passes mass_heavy_1p15 in the 7/7 gauntlet, so
        #    verify fail-closed behavior here with a near-zero-friction perturbation.)
        fail_report = wqp.run_workbench_pick_place_gauntlet(
            trials=({"name": "friction_near_zero_0p08", "vial_friction_scale": 0.08},)
        )
        json.dumps(fail_report, allow_nan=False)
        self.assertEqual(fail_report["schema"], wqp.PICK_PLACE_GAUNTLET_SCHEMA)
        self.assertFalse(fail_report["passed"])
        self.assertEqual(fail_report["total_trials"], 1)
        self.assertEqual(fail_report["passed_trials"], 0)
        self.assertEqual(fail_report["failed_trials"], 1)
        self.assertAlmostEqual(fail_report["pass_rate"], 0.0, places=6)
        self.assertTrue(fail_report["failure_reasons"])
        self.assertTrue(
            all(
                reason.startswith("friction_near_zero_0p08:")
                for reason in fail_report["failure_reasons"]
            )
        )

        # 5. CLI dispatch supports opt-in --mode gauntlet & --mode vial_to_tote
        #    while keeping --mode both backward-compatible.
        with (
            mock.patch.object(
                wqp,
                "run_workbench_pick_place_gauntlet",
                return_value={"schema": wqp.PICK_PLACE_GAUNTLET_SCHEMA, "passed": True},
            ) as gauntlet_spy,
            mock.patch.object(
                wqp,
                "run_workbench_vial_to_tote_harness",
                return_value={"schema": wqp.VIAL_TO_TOTE_SCHEMA, "passed": True},
            ) as tote_spy,
            mock.patch.object(
                wqp, "run_workbench_reach_benchmark", return_value={"reach": True}
            ) as reach_spy,
            mock.patch.object(
                wqp, "run_workbench_manipulation_harness", return_value={"harness": True}
            ) as harness_spy,
        ):
            buf_g = io.StringIO()
            with redirect_stdout(buf_g):
                self.assertEqual(wqp.main(["--mode", "gauntlet"]), 0)
            self.assertEqual(gauntlet_spy.call_count, 1)
            self.assertEqual(
                json.loads(buf_g.getvalue())["schema"], wqp.PICK_PLACE_GAUNTLET_SCHEMA
            )

            buf_t = io.StringIO()
            with redirect_stdout(buf_t):
                self.assertEqual(wqp.main(["--mode", "vial_to_tote"]), 0)
            self.assertEqual(tote_spy.call_count, 1)
            self.assertEqual(json.loads(buf_t.getvalue())["schema"], wqp.VIAL_TO_TOTE_SCHEMA)

            buf_b = io.StringIO()
            with redirect_stdout(buf_b):
                self.assertEqual(wqp.main(["--mode", "both"]), 0)
            self.assertEqual(reach_spy.call_count, 1)
            self.assertEqual(harness_spy.call_count, 1)
            self.assertEqual(
                set(json.loads(buf_b.getvalue())),
                {"reach_benchmark", "manipulation_harness"},
            )

    def test_m15_dynamic_vial_to_tote_insertion_and_fail_closed_contract(self) -> None:
        from tools.anthro import workbench_reach_qp as wqp

        # 1. Tote cavity geometry and hand/tote penetration helpers.
        model, data, _meta = wqp._build_perturbed_pick_place_scene()
        tote_geom = wqp.inspect_tote_cavity_geometry(model, data)
        self.assertAlmostEqual(float(tote_geom["rim_top_z_m"]), 0.98, places=3)
        self.assertAlmostEqual(float(tote_geom["interior_floor_z_m"]), 0.813, places=3)
        # Initial vial is on the tabletop outside the tote cavity.
        outside_eval = wqp.evaluate_vial_in_tote_cavity(
            data.body("prop_calibration_vial").xpos,
            data.body("tote_calibration_tote").xpos,
            data.body("tote_calibration_tote").xmat,
            tote_geom,
        )
        self.assertFalse(outside_eval["inside_cavity"])
        # Centered position at floor height is inside the cavity.
        inside_eval = wqp.evaluate_vial_in_tote_cavity(
            np.array(
                [
                    tote_geom["interior_center_world_m"][0],
                    tote_geom["interior_center_world_m"][1],
                    tote_geom["interior_floor_z_m"],
                ],
                dtype=np.float64,
            ),
            data.body("tote_calibration_tote").xpos,
            data.body("tote_calibration_tote").xmat,
            tote_geom,
        )
        self.assertTrue(inside_eval["inside_cavity"])
        self.assertAlmostEqual(float(inside_eval["min_wall_margin_mm"]), 114.0, places=2)
        self.assertAlmostEqual(
            float(inside_eval["min_vial_edge_wall_clearance_mm"]), 84.0, places=2
        )
        # Wall margin consistency & tote-local Z invariance under vertical translation.
        tote_p = data.body("tote_calibration_tote").xpos.copy()
        tote_r = data.body("tote_calibration_tote").xmat.reshape(3, 3).copy()
        near_wall_in = wqp.evaluate_vial_in_tote_cavity(
            tote_p + tote_r @ np.array([0.0, 0.080, 0.013]),
            tote_p,
            tote_r,
            tote_geom,
            wall_margin_m=0.025,
        )
        self.assertTrue(near_wall_in["inside_cavity"])
        self.assertAlmostEqual(float(near_wall_in["min_wall_margin_mm"]), 34.0, places=2)
        near_wall_out = wqp.evaluate_vial_in_tote_cavity(
            tote_p + tote_r @ np.array([0.0, 0.095, 0.013]),
            tote_p,
            tote_r,
            tote_geom,
            wall_margin_m=0.025,
        )
        self.assertFalse(near_wall_out["inside_cavity"])
        self.assertAlmostEqual(float(near_wall_out["min_wall_margin_mm"]), 19.0, places=2)
        shifted_eval = wqp.evaluate_vial_in_tote_cavity(
            tote_p + np.array([0.0, 0.0, 0.113]),
            tote_p + np.array([0.0, 0.0, 0.100]),
            tote_r,
            tote_geom,
        )
        self.assertTrue(shifted_eval["inside_cavity"])
        ht_check = wqp.compute_hand_tote_penetrations(model, data)
        self.assertEqual(ht_check["penetration_count"], 0)

        # 2. Full dynamic vial-into-tote insertion rollout.
        report = wqp.run_workbench_vial_to_tote_harness()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["schema"], wqp.VIAL_TO_TOTE_SCHEMA)
        self.assertTrue(report["simulation_only"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["manufacturing_release"])
        self.assertTrue(report["nan_free"])
        self.assertTrue(report["scene"]["vial_dynamic_under_gravity"])
        self.assertTrue(report["scene"]["tote_dynamic_under_gravity"])
        self.assertFalse(report["scene"]["attachment_or_object_qpos_rewrite_used"])

        self.assertTrue(report["completed"])
        self.assertTrue(report["passed"])
        self.assertIsNone(report["failure_reason"])
        self.assertEqual(report["failure_reasons"], [])
        self.assertEqual(report["actual_steps"], 1120)
        self.assertEqual(report["actual_substeps"], 5600)
        self.assertEqual(
            [phase["status"] for phase in report["phases"]],
            ["completed"] * 7,
        )

        summary = report["summary"]
        self.assertTrue(summary["grasp_acquired"])
        self.assertGreaterEqual(summary["pinch_max_dwell_substeps"], 5)
        self.assertGreaterEqual(summary["lift_end_rim_clearance_mm"], 15.0)
        self.assertGreaterEqual(summary["transport_min_rim_clearance_mm"], 5.0)
        self.assertLessEqual(summary["transport_end_xy_error_mm"], 50.0)
        self.assertLessEqual(summary["hold_max_drift_mm"], 20.0)
        for idx in (3, 4, 5):
            pm = report["phases"][idx]["metrics"]
            self.assertGreaterEqual(pm["grasp_retention_ratio"], 0.70)
            self.assertTrue(pm["end_grasp_retained"])
            self.assertLessEqual(pm["max_wrist_relative_slip_mm"], 35.0)
        self.assertTrue(summary["place_inside_tote_cavity"])
        self.assertGreaterEqual(summary["place_min_wall_margin_mm"], 25.0)
        self.assertTrue(summary["place_tote_supported"])
        self.assertFalse(report["phases"][6]["metrics"]["table_supported"])
        self.assertLess(report["phases"][4]["metrics"]["end_object_speed_mps"], 0.03)
        self.assertTrue(summary["place_hand_released"])
        self.assertGreaterEqual(summary["place_upright_cosine"], 0.95)
        self.assertLessEqual(summary["place_base_height_error_mm"], 10.0)
        self.assertGreaterEqual(summary["place_settled_dwell_substeps"], 10)
        self.assertLessEqual(summary["max_tote_displacement_mm"], 10.0)
        self.assertGreaterEqual(summary["min_tote_upright_cosine"], 0.98)
        self.assertEqual(summary["total_hand_table_penetration_substeps"], 0)
        self.assertEqual(summary["total_hand_tote_penetration_substeps"], 0)

        # 3. Fail-closed contract on truncated grasp acquisition.
        failed = wqp.run_workbench_vial_to_tote_harness(
            hover_steps=5, pre_grasp_steps=5, pinch_close_steps=1
        )
        json.dumps(failed, allow_nan=False)
        self.assertFalse(failed["completed"])
        self.assertFalse(failed["passed"])
        self.assertIn("grasp_not_acquired", failed["failure_reasons"])
        self.assertEqual(
            [phase["status"] for phase in failed["phases"][:3]],
            ["completed", "completed", "completed"],
        )
        self.assertTrue(all(phase["status"] == "skipped" for phase in failed["phases"][3:]))
        self.assertTrue(
            all(
                phase["skip_reason"] == "grasp_not_acquired"
                for phase in failed["phases"][3:]
            )
        )
        self.assertFalse(failed["summary"]["place_inside_tote_cavity"])
        self.assertIsNone(failed["summary"]["lift_end_rim_clearance_mm"])

    def test_m16_reactive_grasp_7_of_7_tabletop_and_vial_to_tote_gauntlet(self) -> None:
        from contextlib import redirect_stdout
        import hashlib
        import io
        import os
        import subprocess
        from unittest import mock

        from tools.anthro import compose_anthro_scene
        from tools.anthro import workbench_reach_qp as wqp

        # 1. Pure robot-internal tactile feedback helper works on workbench,
        #    bare Anthro-01 scenes, and minimal non-Anthro XML without KeyError.
        model_wb, data_wb, _ = wqp._build_perturbed_pick_place_scene()
        fb_wb = wqp.read_hand_tactile_feedback(model_wb, data_wb)
        self.assertTrue(fb_wb.finite)
        self.assertEqual(fb_wb.thumb_normal_force_n, 0.0)
        self.assertEqual(fb_wb.index_normal_force_n, 0.0)
        self.assertEqual(fb_wb.max_shear_ratio, 0.0)
        self.assertGreater(fb_wb.fingertip_gap_m, 0.01)

        bare_spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=False,
            include_tote=False,
            include_prop=False,
            dynamic_props=False,
            pelvis_weld_stand=True,
        )
        bare_m = bare_spec.compile()
        bare_d = mujoco.MjData(bare_m)
        mujoco.mj_resetDataKeyframe(bare_m, bare_d, 0)
        mujoco.mj_forward(bare_m, bare_d)
        fb_bare = wqp.read_hand_tactile_feedback(bare_m, bare_d)
        self.assertTrue(fb_bare.finite)
        self.assertEqual(fb_bare.thumb_normal_force_n, 0.0)
        self.assertEqual(fb_bare.index_normal_force_n, 0.0)
        self.assertGreater(fb_bare.fingertip_gap_m, 0.01)

        tiny_m = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><body name='b1'><geom type='sphere' size='0.1'/></body></worldbody></mujoco>"
        )
        tiny_d = mujoco.MjData(tiny_m)
        mujoco.mj_forward(tiny_m, tiny_d)
        fb_tiny = wqp.read_hand_tactile_feedback(tiny_m, tiny_d)
        self.assertTrue(fb_tiny.finite)
        self.assertEqual(fb_tiny.thumb_normal_force_n, 0.0)
        self.assertEqual(fb_tiny.index_normal_force_n, 0.0)
        self.assertEqual(fb_tiny.fingertip_gap_m, 0.0)

        # 2. Full default 7-trial tabletop perturbation gauntlet passes 7/7 with
        #    zero hand/table penetrations and active tactile/proprioceptive feedback.
        gauntlet = wqp.run_workbench_pick_place_gauntlet()
        json.dumps(gauntlet, allow_nan=False)
        self.assertEqual(gauntlet["schema"], wqp.PICK_PLACE_GAUNTLET_SCHEMA)
        self.assertTrue(gauntlet["simulation_only"])
        self.assertFalse(gauntlet["physical_operation_authorized"])
        self.assertFalse(gauntlet["manufacturing_release"])
        self.assertTrue(gauntlet["nan_free"])
        self.assertTrue(gauntlet["passed"])
        self.assertEqual(gauntlet["total_trials"], 7)
        self.assertEqual(gauntlet["passed_trials"], 7)
        self.assertEqual(gauntlet["failed_trials"], 0)
        self.assertAlmostEqual(gauntlet["pass_rate"], 1.0, places=6)
        self.assertEqual(gauntlet["failure_reasons"], [])
        self.assertIsNone(gauntlet["failure_reason"])
        self.assertEqual(gauntlet["worst_case"]["total_hand_table_penetration_substeps"], 0)
        self.assertLessEqual(gauntlet["worst_case"]["max_wrist_relative_slip_mm"], 35.0)
        self.assertGreaterEqual(gauntlet["worst_case"]["min_place_upright_cosine"], 0.95)
        self.assertGreaterEqual(gauntlet["worst_case"]["min_grasp_retention_ratio"], 0.70)
        for trial in gauntlet["trials"]:
            self.assertTrue(trial["passed"], msg=f"{trial['name']} failed: {trial['failure_reasons']}")
            self.assertEqual(trial["hand_table_penetration_substeps"], 0)
            rtel = trial["reactive_telemetry"]
            self.assertGreater(rtel["reactive_active_steps"], 0)
            self.assertGreater(rtel["peak_thumb_normal_force_n"], 0.0)
            self.assertGreater(rtel["peak_index_normal_force_n"], 0.0)

        # 3. Causality ablation & out-of-envelope fail-closed checks:
        #    disabling reactive_grasp degrades perturbed grasp retention, and
        #    extreme mass (3.0x) fails closed honestly.
        ablation = wqp.run_workbench_pick_place_harness(
            vial_xy_offset_m=(0.008, 0.0), reactive_grasp=False
        )
        json.dumps(ablation, allow_nan=False)
        self.assertFalse(ablation["passed"])
        self.assertEqual(ablation["reactive_telemetry"]["reactive_active_steps"], 0)

        extreme_mass = wqp.run_workbench_pick_place_harness(vial_mass_scale=3.0)
        json.dumps(extreme_mass, allow_nan=False)
        self.assertFalse(extreme_mass["passed"])
        self.assertTrue(extreme_mass["failure_reasons"])

        # 4. Opt-in dynamic vial-into-tote perturbation gauntlet input validation,
        #    full default 7/7 pass, fail-closed trials, cross-CPU determinism, and
        #    CLI dispatch.
        with self.assertRaises(ValueError):
            wqp.run_workbench_vial_to_tote_gauntlet(trials=[])
        with self.assertRaises(ValueError):
            wqp.run_workbench_vial_to_tote_gauntlet(trials=["bad"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            wqp.run_workbench_vial_to_tote_gauntlet(
                trials=[{"name": "bad_xy", "vial_xy_offset_m": (0.0,)}]
            )

        v2t_pass = wqp.run_workbench_vial_to_tote_gauntlet()
        json.dumps(v2t_pass, allow_nan=False)
        self.assertEqual(v2t_pass["schema"], wqp.VIAL_TO_TOTE_GAUNTLET_SCHEMA)
        self.assertTrue(v2t_pass["simulation_only"])
        self.assertFalse(v2t_pass["physical_operation_authorized"])
        self.assertFalse(v2t_pass["manufacturing_release"])
        self.assertTrue(v2t_pass["nan_free"])
        self.assertTrue(v2t_pass["passed"])
        self.assertEqual(v2t_pass["total_trials"], 7)
        self.assertEqual(v2t_pass["passed_trials"], 7)
        self.assertEqual(v2t_pass["failed_trials"], 0)
        self.assertAlmostEqual(v2t_pass["pass_rate"], 1.0, places=6)
        self.assertEqual(v2t_pass["failure_reasons"], [])
        self.assertIsNone(v2t_pass["failure_reason"])
        self.assertEqual(v2t_pass["worst_case"]["total_hand_table_penetration_substeps"], 0)
        self.assertEqual(v2t_pass["worst_case"]["total_hand_tote_penetration_substeps"], 0)
        self.assertEqual(v2t_pass["worst_case"]["total_hand_tote_contact_substeps"], 0)
        self.assertLessEqual(v2t_pass["worst_case"]["max_wrist_relative_slip_mm"], 35.0)
        self.assertGreaterEqual(v2t_pass["worst_case"]["min_lift_end_rim_clearance_mm"], 15.0)
        self.assertGreaterEqual(v2t_pass["worst_case"]["min_transport_rim_clearance_mm"], 5.0)
        self.assertGreaterEqual(v2t_pass["worst_case"]["min_place_wall_margin_mm"], 25.0)
        self.assertGreaterEqual(v2t_pass["worst_case"]["min_place_upright_cosine"], 0.95)
        self.assertGreaterEqual(v2t_pass["worst_case"]["min_tote_upright_cosine"], 0.95)
        for trial in v2t_pass["trials"]:
            self.assertTrue(
                trial["passed"],
                msg=f"vial_to_tote {trial['name']} failed: {trial['failure_reasons']}",
            )
            self.assertEqual(trial["hand_table_penetration_substeps"], 0)
            self.assertEqual(trial["hand_tote_penetration_substeps"], 0)
            self.assertEqual(trial["hand_tote_contact_substeps"], 0)
            self.assertGreater(trial["reactive_telemetry"]["reactive_active_steps"], 0)

        v2t_fail = wqp.run_workbench_vial_to_tote_gauntlet(
            trials=(
                {
                    "name": "truncated_pinch",
                    "hover_steps": 5,
                    "pre_grasp_steps": 5,
                    "pinch_close_steps": 1,
                },
                {"name": "friction_near_zero_0p08", "vial_friction_scale": 0.08},
            )
        )
        json.dumps(v2t_fail, allow_nan=False)
        self.assertEqual(v2t_fail["schema"], wqp.VIAL_TO_TOTE_GAUNTLET_SCHEMA)
        self.assertFalse(v2t_fail["passed"])
        self.assertEqual(v2t_fail["total_trials"], 2)
        self.assertEqual(v2t_fail["passed_trials"], 0)
        self.assertEqual(v2t_fail["failed_trials"], 2)
        self.assertAlmostEqual(v2t_fail["pass_rate"], 0.0, places=6)
        self.assertIn("truncated_pinch:grasp_not_acquired", v2t_fail["failure_reasons"])
        self.assertTrue(
            any(
                r.startswith("friction_near_zero_0p08:")
                for r in v2t_fail["failure_reasons"]
            )
        )

        # 5. Cross-CPU determinism: reactive pick-and-place emits bit-for-bit
        #    identical JSON across OPENBLAS_CORETYPE architectures.
        det_hashes: list[str] = []
        for coretype in ("PRESCOTT", "Haswell"):
            env = dict(os.environ)
            env["OPENBLAS_CORETYPE"] = coretype
            env["OPENBLAS_NUM_THREADS"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "tools" / "anthro" / "workbench_reach_qp.py"),
                    "--mode",
                    "pick_place",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(proc.stdout)
            self.assertTrue(parsed["passed"])
            det_hashes.append(hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest())
        self.assertEqual(det_hashes[0], det_hashes[1])

        # 6. CLI --mode vial_to_tote_gauntlet dispatch preserves legacy --mode both.
        with (
            mock.patch.object(
                wqp,
                "run_workbench_vial_to_tote_gauntlet",
                return_value={"schema": wqp.VIAL_TO_TOTE_GAUNTLET_SCHEMA, "passed": False},
            ) as v2t_gauntlet_spy,
            mock.patch.object(
                wqp, "run_workbench_reach_benchmark", return_value={"reach": True}
            ) as reach_spy,
            mock.patch.object(
                wqp, "run_workbench_manipulation_harness", return_value={"harness": True}
            ) as harness_spy,
        ):
            buf_vg = io.StringIO()
            with redirect_stdout(buf_vg):
                self.assertEqual(wqp.main(["--mode", "vial_to_tote_gauntlet"]), 0)
            self.assertEqual(v2t_gauntlet_spy.call_count, 1)
            self.assertEqual(
                json.loads(buf_vg.getvalue())["schema"], wqp.VIAL_TO_TOTE_GAUNTLET_SCHEMA
            )

            buf_b = io.StringIO()
            with redirect_stdout(buf_b):
                self.assertEqual(wqp.main(["--mode", "both"]), 0)
            self.assertEqual(reach_spy.call_count, 1)
            self.assertEqual(harness_spy.call_count, 1)
            self.assertEqual(
                set(json.loads(buf_b.getvalue())),
                {"reach_benchmark", "manipulation_harness"},
            )

    def test_m17_multiaxis_bimanual_and_unwelded_balance(self) -> None:
        from contextlib import redirect_stdout
        import hashlib
        import io
        import os
        import subprocess
        from unittest import mock

        from tools.anthro import bimanual_tote_qp as bmqp
        from tools.anthro import stand_balance_qp as sbqp
        from tools.anthro import workbench_reach_qp as wqp

        # 1. Bilateral fingertip tactile helper supports both hands symmetrically
        #    and fails closed on invalid hand_side.
        model_wb, data_wb, _ = wqp._build_perturbed_pick_place_scene()
        bilateral_wb = wqp.read_bilateral_hand_tactile_feedback(model_wb, data_wb)
        self.assertEqual(set(bilateral_wb.keys()), {"r", "l"})
        for side in ("r", "l"):
            fb = bilateral_wb[side]
            self.assertTrue(fb.finite)
            self.assertEqual(fb.thumb_normal_force_n, 0.0)
            self.assertEqual(fb.index_normal_force_n, 0.0)
            self.assertGreater(fb.fingertip_gap_m, 0.01)
        with self.assertRaises(ValueError):
            wqp.read_hand_tactile_feedback(model_wb, data_wb, hand_side="x")

        tiny_m = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><body name='b1'><geom type='sphere' size='0.1'/></body></worldbody></mujoco>"
        )
        tiny_d = mujoco.MjData(tiny_m)
        mujoco.mj_forward(tiny_m, tiny_d)
        bilateral_tiny = wqp.read_bilateral_hand_tactile_feedback(tiny_m, tiny_d)
        for side in ("r", "l"):
            self.assertTrue(bilateral_tiny[side].finite)
            self.assertEqual(bilateral_tiny[side].fingertip_gap_m, 0.0)

        # 2. Track A: pre-grasp wrist damping metrics + combined multi-axis gauntlet
        #    (8/8 tabletop, previously failing vial-to-tote combined corners, and
        #    fail-closed out-of-envelope combined perturbation).
        with self.assertRaises(ValueError):
            wqp.run_workbench_multi_axis_gauntlet(trials=[])
        with self.assertRaises(ValueError):
            wqp.run_workbench_multi_axis_gauntlet(task="invalid_task")
        with self.assertRaises(ValueError):
            wqp.run_workbench_multi_axis_gauntlet(
                trials=[{"name": "bad_xy", "vial_xy_offset_m": (0.0,)}]
            )

        nom_pp = wqp.run_workbench_pick_place_harness()
        json.dumps(nom_pp, allow_nan=False)
        self.assertTrue(nom_pp["passed"])
        for phase_idx in (1, 2):
            wvel = nom_pp["phases"][phase_idx]["wrist_velocity_rad_s"]
            self.assertIsNotNone(wvel)
            for jn in ("pro_sup_l", "deviation_l", "flexion_l"):
                self.assertLess(float(wvel["max"][jn]), 1.5)
                self.assertLess(float(wvel["rms"][jn]), 0.8)

        nom_v2t = wqp.run_workbench_vial_to_tote_harness()
        json.dumps(nom_v2t, allow_nan=False)
        self.assertTrue(nom_v2t["passed"])
        for phase_idx in (1, 2):
            wvel = nom_v2t["phases"][phase_idx]["wrist_velocity_rad_s"]
            self.assertIsNotNone(wvel)
            for jn in ("pro_sup_l", "deviation_l", "flexion_l"):
                self.assertLess(float(wvel["max"][jn]), 1.5)
                self.assertLess(float(wvel["rms"][jn]), 0.8)

        ma_tabletop = wqp.run_workbench_multi_axis_gauntlet(task="tabletop")
        json.dumps(ma_tabletop, allow_nan=False)
        self.assertEqual(ma_tabletop["schema"], wqp.MULTI_AXIS_GAUNTLET_SCHEMA)
        self.assertEqual(ma_tabletop["task"], "tabletop")
        self.assertTrue(ma_tabletop["simulation_only"])
        self.assertFalse(ma_tabletop["physical_operation_authorized"])
        self.assertFalse(ma_tabletop["manufacturing_release"])
        self.assertTrue(ma_tabletop["nan_free"])
        self.assertTrue(ma_tabletop["passed"])
        self.assertEqual(ma_tabletop["total_trials"], 8)
        self.assertEqual(ma_tabletop["passed_trials"], 8)
        self.assertEqual(ma_tabletop["failed_trials"], 0)
        self.assertAlmostEqual(ma_tabletop["pass_rate"], 1.0, places=6)
        self.assertEqual(ma_tabletop["failure_reasons"], [])
        self.assertEqual(
            ma_tabletop["worst_case"]["total_hand_table_penetration_substeps"], 0
        )
        self.assertLessEqual(
            ma_tabletop["worst_case"]["max_wrist_relative_slip_mm"], 35.0
        )
        self.assertGreaterEqual(
            ma_tabletop["worst_case"]["min_grasp_retention_ratio"], 0.70
        )
        self.assertGreaterEqual(
            ma_tabletop["worst_case"]["min_place_upright_cosine"], 0.95
        )

        v2t_corners = tuple(
            trial
            for trial in wqp.DEFAULT_MULTI_AXIS_GAUNTLET_TRIALS
            if trial["name"]
            in (
                "mass_light_0p95_friction_low_0p90",
                "mass_heavy_1p15_friction_low_0p90",
                "xy_minus_5_4_mass_heavy_1p15_friction_low_0p90",
            )
        )
        ma_v2t = wqp.run_workbench_multi_axis_gauntlet(
            trials=v2t_corners, task="vial_to_tote"
        )
        json.dumps(ma_v2t, allow_nan=False)
        self.assertEqual(ma_v2t["schema"], wqp.MULTI_AXIS_GAUNTLET_SCHEMA)
        self.assertEqual(ma_v2t["task"], "vial_to_tote")
        self.assertTrue(ma_v2t["passed"])
        self.assertEqual(ma_v2t["passed_trials"], 3)
        self.assertEqual(ma_v2t["worst_case"]["total_hand_table_penetration_substeps"], 0)
        self.assertEqual(ma_v2t["worst_case"]["total_hand_tote_penetration_substeps"], 0)
        self.assertEqual(ma_v2t["worst_case"]["total_hand_tote_contact_substeps"], 0)

        ma_fail = wqp.run_workbench_multi_axis_gauntlet(
            trials=(
                {
                    "name": "out_of_envelope_heavy_ice",
                    "vial_xy_offset_m": (0.006, 0.0),
                    "vial_mass_scale": 2.5,
                    "vial_friction_scale": 0.10,
                },
            ),
            task="tabletop",
        )
        json.dumps(ma_fail, allow_nan=False)
        self.assertFalse(ma_fail["passed"])
        self.assertEqual(ma_fail["failed_trials"], 1)
        self.assertTrue(
            any(
                r.startswith("out_of_envelope_heavy_ice:")
                for r in ma_fail["failure_reasons"]
            )
        )

        # 3. Track B: dynamic bimanual calibration_tote handle grasp/lift/shift/settle,
        #    consecutive rim-contact dwell gating, partial phase_steps safety, pure
        #    vertical lift (lateral_shift_m=0.0), and fail-closed truncated grasp.
        with self.assertRaises(ValueError):
            bmqp.run_bimanual_tote_harness(frame_skip=0)

        non_rim_end = (
            [
                bmqp.BimanualToteContactSnapshot(
                    right_hand_tote_force_n=10.0,
                    left_hand_tote_force_n=10.0,
                    right_handle_rim_contacts=1,
                    left_handle_rim_contacts=1,
                )
            ]
            * 5
            + [bmqp.BimanualToteContactSnapshot()] * 5
            + [
                bmqp.BimanualToteContactSnapshot(
                    right_hand_tote_force_n=10.0,
                    left_hand_tote_force_n=10.0,
                    right_handle_rim_contacts=0,
                    left_handle_rim_contacts=0,
                )
            ]
            * 5
        )
        non_rim_eval = bmqp.evaluate_bilateral_grasp_dwell(non_rim_end)
        self.assertFalse(non_rim_eval["acquired"])
        self.assertEqual(non_rim_eval["end_consecutive_rim_qualified_substeps"], 0)

        partial_stepper = bmqp.BimanualToteStepper.from_scene_data(
            model_wb, wqp.build_coupling_topology(), data_wb, phase_steps={"approach": 10}
        )
        self.assertEqual(partial_stepper.phase_info_at(20)[0], "pre_grasp")
        with self.assertRaises(ValueError):
            bmqp.BimanualToteStepper.from_scene_data(
                model_wb,
                wqp.build_coupling_topology(),
                data_wb,
                phase_steps={"unknown_phase": 5},
            )

        bm_report = bmqp.run_bimanual_tote_harness()
        json.dumps(bm_report, allow_nan=False)
        self.assertEqual(bm_report["schema"], bmqp.BIMANUAL_TOTE_SCHEMA)
        self.assertTrue(bm_report["simulation_only"])
        self.assertFalse(bm_report["physical_operation_authorized"])
        self.assertFalse(bm_report["manufacturing_release"])
        self.assertTrue(bm_report["nan_free"])
        self.assertTrue(bm_report["scene"]["tote_dynamic_under_gravity"])
        self.assertFalse(bm_report["scene"]["attachment_or_object_qpos_rewrite_used"])
        self.assertEqual(
            bm_report["controller"]["tactile_feedback_mode"],
            "bilateral_fingertip_contact_zero_oracle",
        )
        self.assertTrue(bm_report["completed"])
        self.assertTrue(bm_report["passed"])
        self.assertEqual(bm_report["failure_reasons"], [])
        bm_sum = bm_report["summary"]
        self.assertTrue(bm_sum["bilateral_grasp_acquired"])
        self.assertGreaterEqual(bm_sum["lift_end_clearance_mm"], 15.0)
        self.assertGreaterEqual(bm_sum["hold_min_clearance_mm"], 10.0)
        self.assertGreaterEqual(bm_sum["hold_min_base_corner_clearance_mm"], 1.0)
        self.assertGreaterEqual(bm_sum["hold_airborne_ratio"], 0.95)
        self.assertGreaterEqual(bm_sum["shift_min_base_corner_clearance_mm"], 1.0)
        self.assertGreaterEqual(bm_sum["shift_airborne_ratio"], 0.95)
        self.assertGreaterEqual(bm_sum["shift_end_lateral_x_mm"], 35.75)
        self.assertGreaterEqual(bm_sum["settle_upright_cosine"], 0.98)
        self.assertLessEqual(bm_sum["settle_base_height_error_mm"], 5.0)
        self.assertTrue(bm_sum["settle_table_supported"])
        self.assertTrue(bm_sum["settle_both_hands_released"])
        self.assertGreaterEqual(bm_sum["settle_dwell_substeps"], 10)
        self.assertGreaterEqual(bm_sum["peak_right_hand_tote_force_n"], 2.0)
        self.assertGreaterEqual(bm_sum["peak_left_hand_tote_force_n"], 2.0)
        self.assertEqual(bm_sum["total_hand_table_penetration_substeps"], 0)

        bm_vertical = bmqp.run_bimanual_tote_harness(lateral_shift_m=0.0)
        json.dumps(bm_vertical, allow_nan=False)
        self.assertTrue(bm_vertical["passed"], msg=bm_vertical["failure_reasons"])
        self.assertEqual(bm_vertical["thresholds"]["min_lateral_shift_mm"], 0.0)
        self.assertGreaterEqual(bm_vertical["summary"]["hold_airborne_ratio"], 0.95)
        self.assertGreaterEqual(bm_vertical["summary"]["shift_airborne_ratio"], 0.95)

        bm_fail = bmqp.run_bimanual_tote_harness(
            phase_steps={"approach": 5, "pre_grasp": 5, "grasp_close": 1}
        )
        json.dumps(bm_fail, allow_nan=False)
        self.assertFalse(bm_fail["completed"])
        self.assertFalse(bm_fail["passed"])
        self.assertIn("bilateral_grasp_not_acquired", bm_fail["failure_reasons"])
        self.assertTrue(all(p["status"] == "skipped" for p in bm_fail["phases"][3:]))

        # 4. Track C: unwelded floating-base 416-muscle standing balance + push
        #    recovery + fail-closed baselines + min_duration_s enforcement.
        with self.assertRaises(ValueError):
            sbqp.run_stand_balance_harness(mode="bad_mode")
        with self.assertRaises(ValueError):
            sbqp.run_stand_balance_harness(duration_s=0.0)
        with self.assertRaises(ValueError):
            sbqp.run_stand_balance_harness(frame_skip=0)
        with self.assertRaises(ValueError):
            sbqp.run_stand_balance_harness(min_duration_s=0.0)

        sb_short = sbqp.run_stand_balance_harness(
            duration_s=1.0, mode="qp_balance", trial_name="short_below_min_duration"
        )
        json.dumps(sb_short, allow_nan=False)
        self.assertFalse(sb_short["passed"])
        self.assertIn("duration_below_threshold", sb_short["failure_reasons"])

        sb_suite = sbqp.run_stand_balance_suite()
        json.dumps(sb_suite, allow_nan=False)
        self.assertEqual(sb_suite["schema"], sbqp.STAND_BALANCE_SUITE_SCHEMA)
        self.assertTrue(sb_suite["simulation_only"])
        self.assertFalse(sb_suite["physical_operation_authorized"])
        self.assertFalse(sb_suite["manufacturing_release"])
        self.assertTrue(sb_suite["nan_free"])
        self.assertTrue(sb_suite["passed"])
        self.assertEqual(sb_suite["total_trials"], 7)
        self.assertEqual(sb_suite["matched_trials"], 7)
        self.assertEqual(sb_suite["failure_reasons"], [])

        by_name = {t["trial_name"]: t for t in sb_suite["trials"]}
        self.assertTrue(by_name["quiet_stand_6s"]["passed"])
        self.assertGreaterEqual(by_name["quiet_stand_6s"]["sim_time_s"], 5.0)
        self.assertGreaterEqual(by_name["quiet_stand_6s"]["metrics"]["min_com_z_m"], 0.78)
        self.assertLessEqual(by_name["quiet_stand_6s"]["metrics"]["max_pelvis_tilt_deg"], 15.0)
        self.assertGreaterEqual(
            by_name["quiet_stand_6s"]["metrics"]["bilateral_support_ratio"], 0.90
        )
        for push_name in (
            "push_forward_12ns",
            "push_backward_12ns",
            "push_lateral_pos_x_12ns",
            "push_lateral_neg_x_12ns",
        ):
            self.assertTrue(by_name[push_name]["passed"])
            self.assertEqual(
                by_name[push_name]["perturbation"]["push_applied_substeps"], 75
            )
            self.assertAlmostEqual(
                by_name[push_name]["perturbation"]["push_impulse_ns"], 12.0, places=4
            )
        self.assertFalse(by_name["tonic_baseline_collapse"]["passed"])
        self.assertTrue(by_name["tonic_baseline_collapse"]["matched_expectation"])
        self.assertFalse(by_name["extreme_push_fail_closed_87p5ns"]["passed"])
        self.assertTrue(by_name["extreme_push_fail_closed_87p5ns"]["matched_expectation"])
        self.assertEqual(
            by_name["extreme_push_fail_closed_87p5ns"]["perturbation"]["push_applied_substeps"],
            125,
        )
        self.assertAlmostEqual(
            by_name["extreme_push_fail_closed_87p5ns"]["perturbation"]["push_impulse_ns"],
            87.5,
            places=4,
        )

        # 5. Cross-CPU determinism across OPENBLAS_CORETYPE (PRESCOTT vs Haswell)
        #    for Track B (bimanual tote) and Track C (unwelded stand balance).
        for script_rel, extra_args in (
            ("tools/anthro/bimanual_tote_qp.py", []),
            (
                "tools/anthro/stand_balance_qp.py",
                ["--mode", "quiet", "--duration-s", "5.0"],
            ),
        ):
            det_hashes: list[str] = []
            for coretype in ("PRESCOTT", "Haswell"):
                env = dict(os.environ)
                env["OPENBLAS_CORETYPE"] = coretype
                env["OPENBLAS_NUM_THREADS"] = "1"
                proc = subprocess.run(
                    [sys.executable, "-B", str(REPO_ROOT / script_rel), *extra_args],
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                parsed = json.loads(proc.stdout)
                self.assertTrue(parsed["passed"])
                if script_rel.endswith("stand_balance_qp.py"):
                    self.assertFalse(parsed["scene"]["pelvis_weld_stand"])
                    self.assertFalse(parsed["scene"]["pelvis_weld_equality_present"])
                    self.assertFalse(parsed["scene"]["external_stabilizing_wrench_used"])
                    self.assertEqual(parsed["scene"]["actuator_count"], 416)
                det_hashes.append(hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest())
            self.assertEqual(det_hashes[0], det_hashes[1], msg=f"determinism mismatch for {script_rel}")

        # 6. CLI dispatch for new M17 modes preserves legacy --mode both.
        with (
            mock.patch.object(
                wqp,
                "run_workbench_multi_axis_gauntlet",
                return_value={"schema": wqp.MULTI_AXIS_GAUNTLET_SCHEMA, "passed": True},
            ) as ma_spy,
            mock.patch.object(
                bmqp,
                "run_bimanual_tote_harness",
                return_value={"schema": bmqp.BIMANUAL_TOTE_SCHEMA, "passed": True},
            ) as bm_spy,
            mock.patch.object(
                sbqp,
                "run_stand_balance_suite",
                return_value={"schema": sbqp.STAND_BALANCE_SUITE_SCHEMA, "passed": True},
            ) as sb_spy,
            mock.patch.object(
                wqp, "run_workbench_reach_benchmark", return_value={"reach": True}
            ) as reach_spy,
            mock.patch.object(
                wqp, "run_workbench_manipulation_harness", return_value={"harness": True}
            ) as harness_spy,
        ):
            for mode_arg, expected_schema in (
                ("multi_axis_gauntlet", wqp.MULTI_AXIS_GAUNTLET_SCHEMA),
                ("vial_to_tote_multi_axis_gauntlet", wqp.MULTI_AXIS_GAUNTLET_SCHEMA),
                ("bimanual_tote", bmqp.BIMANUAL_TOTE_SCHEMA),
                ("stand_balance", sbqp.STAND_BALANCE_SUITE_SCHEMA),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    self.assertEqual(wqp.main(["--mode", mode_arg]), 0)
                self.assertEqual(json.loads(buf.getvalue())["schema"], expected_schema)
            self.assertEqual(ma_spy.call_count, 2)
            self.assertEqual(bm_spy.call_count, 1)
            self.assertEqual(sb_spy.call_count, 1)

            buf_b = io.StringIO()
            with redirect_stdout(buf_b):
                self.assertEqual(wqp.main(["--mode", "both"]), 0)
            self.assertEqual(reach_spy.call_count, 1)
            self.assertEqual(harness_spy.call_count, 1)
            self.assertEqual(
                set(json.loads(buf_b.getvalue())),
                {"reach_benchmark", "manipulation_harness"},
            )

    def test_m18_tactile_bimanual_tote_gauntlet_compliance_and_fail_closed(self) -> None:
        from tools.anthro import bimanual_tote_qp as bq

        nominal = bq.run_bimanual_tote_harness()
        self.assertTrue(nominal["passed"], nominal.get("failure_reasons"))
        self.assertEqual(nominal["failure_reasons"], [])
        self.assertTrue(nominal["controller"]["handle_targets_blind_to_perturbation"])
        self.assertEqual(
            nominal["controller"]["tactile_centering_mode"],
            "bilateral_five_fingertip_centering_zero_oracle",
        )
        self.assertLess(
            float(nominal["summary"]["peak_hand_tote_force_n"]),
            159.0,
        )
        self.assertEqual(int(nominal["summary"]["total_hand_table_penetration_substeps"]), 0)
        json.dumps(nominal, allow_nan=False)

        gauntlet = bq.run_bimanual_tote_gauntlet()
        self.assertTrue(gauntlet["passed"], gauntlet.get("failure_reasons"))
        self.assertEqual(gauntlet["failure_reasons"], [])
        self.assertEqual(int(gauntlet["in_envelope_total"]), 12)
        self.assertEqual(int(gauntlet["in_envelope_passed_count"]), 12)
        self.assertEqual(int(gauntlet["out_of_envelope_total"]), 4)
        self.assertEqual(int(gauntlet["out_of_envelope_failed_closed_count"]), 4)
        self.assertLess(
            float(gauntlet["max_in_envelope_hand_tote_force_n"]),
            159.0,
        )
        by_name = {t["name"]: t for t in gauntlet["trials"]}
        for in_name in (
            "nominal",
            "offset_x_+1mm",
            "offset_x_-1mm",
            "offset_x_+2mm",
            "offset_x_-1.5mm",
            "offset_x_-2mm",
            "offset_y_+2mm",
            "offset_y_-2mm",
            "mass_0.90x",
            "mass_1.10x",
            "mass_1.20x",
            "offset_x_+1mm_mass_1.10x",
        ):
            self.assertTrue(by_name[in_name]["passed"], by_name[in_name].get("failure_reasons"))
            self.assertEqual(int(by_name[in_name]["total_hand_table_penetration_substeps"]), 0)
            self.assertLess(float(by_name[in_name]["peak_hand_tote_force_n"]), 159.0)
        for oob_name in (
            "oob_offset_x_+35mm",
            "oob_offset_y_+18mm",
            "oob_mass_4.50x",
            "oob_truncated_grasp_close",
        ):
            self.assertFalse(by_name[oob_name]["passed"])
            self.assertTrue(by_name[oob_name]["failure_reasons"])
            self.assertTrue(by_name[oob_name]["nan_free"])
        json.dumps(gauntlet, allow_nan=False)

        # Cross-CPU bit-for-bit JSON SHA-256 check for tactile +1mm / 1.10x trial.
        hashes: set[str] = set()
        for cpu in ("PRESCOTT", "Zen"):
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OPENBLAS_CORETYPE"] = cpu
            code = (
                "import hashlib, json; "
                "from tools.anthro import bimanual_tote_qp as bq; "
                "r = bq.run_bimanual_tote_harness(lateral_shift_m=0.0, tote_offset_xy_m=(0.001, 0.0), tote_mass_scale=1.10); "
                "s = json.dumps(r, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False); "
                "print(hashlib.sha256(s.encode()).hexdigest())"
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            hashes.add(res.stdout.strip().splitlines()[-1])
        self.assertEqual(len(hashes), 1)

    def test_m18_unwelded_pick_place_vial_to_tote_stretch_and_cli(self) -> None:
        from tools.anthro import (
            bimanual_tote_qp as bq,
            unwelded_manipulation_qp as uq,
            workbench_reach_qp as wqp,
        )

        suite = uq.run_unwelded_manipulation_suite()
        self.assertTrue(suite["passed"], suite.get("failure_reasons"))
        self.assertEqual(
            suite["required_checks"],
            {
                "unwelded_pick_place": True,
                "unwelded_vial_to_tote": True,
                "fail_closed_truncated_grasp": True,
                "fail_closed_unrecoverable_push": True,
            },
        )
        json.dumps(suite, allow_nan=False)

        pp = suite["cases"]["unwelded_pick_place"]
        v2t = suite["cases"]["unwelded_vial_to_tote"]
        for rep in (pp, v2t):
            self.assertTrue(rep["passed"])
            self.assertFalse(rep["scene"]["pelvis_weld_stand"])
            self.assertFalse(rep["scene"]["pelvis_weld_equality_present"])
            self.assertFalse(rep["scene"]["external_stabilizing_wrench_used"])
            self.assertTrue(rep["controller"]["zero_moving_object_oracle"])
            self.assertTrue(rep["balance"]["passed"])
            self.assertGreaterEqual(float(rep["balance"]["bilateral_support_ratio"]), 0.85)
            self.assertEqual(int(rep["summary"]["total_hand_table_penetration_substeps"]), 0)
        self.assertTrue(v2t["summary"]["place_cavity"]["inside_cavity"])
        self.assertEqual(int(v2t["summary"]["total_hand_tote_penetration_substeps"]), 0)

        for fc_key in ("fail_closed_truncated_grasp", "fail_closed_unrecoverable_push"):
            fc = suite["cases"][fc_key]
            self.assertFalse(fc["passed"])
            self.assertTrue(fc["failure_reasons"])
            self.assertTrue(fc["nan_free"])

        # Stretch-goal unwelded bimanual tote lift & shift (no physics shortcuts).
        for skey in (
            "stretch_unwelded_bimanual_tote_vertical",
            "stretch_unwelded_bimanual_tote_shift",
        ):
            st = suite["cases"][skey]
            self.assertTrue(st["passed"], st.get("failure_reasons"))
            self.assertEqual(st["failure_reasons"], [])
            self.assertFalse(st["scene"]["pelvis_weld_stand"])
            self.assertFalse(st["scene"]["pelvis_weld_equality_present"])
            self.assertFalse(st["scene"]["external_stabilizing_wrench_used"])
            self.assertTrue(st["controller"]["zero_moving_object_oracle"])
            self.assertTrue(st["balance"]["passed"])
            self.assertGreaterEqual(float(st["balance"]["bilateral_support_ratio"]), 0.85)
            self.assertTrue(st["summary"]["bilateral_grasp_acquired"])
            self.assertGreater(float(st["summary"]["lift_end_clearance_mm"]), 100.0)
            self.assertEqual(int(st["summary"]["total_hand_table_penetration_substeps"]), 0)

        # CLI routing checks (including zero regression on legacy --mode both).
        with (
            mock.patch.object(bq, "run_bimanual_tote_gauntlet", return_value={"schema": "gauntlet_ok"}) as g_spy,
            mock.patch.object(uq, "run_unwelded_pick_place_harness", return_value={"schema": "uw_pp_ok"}) as pp_spy,
            mock.patch.object(uq, "run_unwelded_vial_to_tote_harness", return_value={"schema": "uw_v2t_ok"}) as v2t_spy,
            mock.patch.object(uq, "run_unwelded_bimanual_tote_harness", return_value={"schema": "uw_bm_ok"}) as bm_spy,
            mock.patch.object(uq, "run_unwelded_manipulation_suite", return_value={"schema": "uw_suite_ok"}) as sw_spy,
        ):
            for mode_arg, exp_schema in (
                ("bimanual_tote_gauntlet", "gauntlet_ok"),
                ("unwelded_pick_place", "uw_pp_ok"),
                ("unwelded_vial_to_tote", "uw_v2t_ok"),
                ("unwelded_bimanual_tote", "uw_bm_ok"),
                ("unwelded_suite", "uw_suite_ok"),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    self.assertEqual(wqp.main(["--mode", mode_arg]), 0)
                self.assertEqual(json.loads(buf.getvalue())["schema"], exp_schema)
            self.assertEqual(g_spy.call_count, 1)
            self.assertEqual(pp_spy.call_count, 1)
            self.assertEqual(v2t_spy.call_count, 1)
            self.assertEqual(bm_spy.call_count, 1)
            self.assertEqual(sw_spy.call_count, 1)

        # Cross-CPU bit-for-bit JSON SHA-256 parity on unwelded pick-place harness.
        uw_hashes: set[str] = set()
        for cpu in ("PRESCOTT", "SkylakeX"):
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OPENBLAS_CORETYPE"] = cpu
            code = (
                "import hashlib, json; "
                "from tools.anthro import unwelded_manipulation_qp as uq; "
                "r = uq.run_unwelded_pick_place_harness(); "
                "s = json.dumps(r, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False); "
                "print(hashlib.sha256(s.encode()).hexdigest())"
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            uw_hashes.add(res.stdout.strip().splitlines()[-1])
        self.assertEqual(len(uw_hashes), 1)

    def test_m19_track_a_unwelded_perturbation_gauntlet_and_cli(self) -> None:
        from tools.anthro import (
            bipedal_step_qp as bsq,
            unwelded_manipulation_qp as uq,
            workbench_reach_qp as wqp,
        )

        # Verify default 16-trial gauntlet inventory (13 in-envelope + 3 fail-closed).
        self.assertEqual(len(uq.DEFAULT_UNWELDED_GAUNTLET_SPECS), 16)
        in_specs = [s for s in uq.DEFAULT_UNWELDED_GAUNTLET_SPECS if s["expected_pass"]]
        fc_specs = [s for s in uq.DEFAULT_UNWELDED_GAUNTLET_SPECS if not s["expected_pass"]]
        self.assertEqual(len(in_specs), 13)
        self.assertEqual(len(fc_specs), 3)

        # Fail-closed input validation.
        with self.assertRaises(ValueError):
            uq.run_unwelded_pick_place_harness(vial_mass_scale=-0.5)
        with self.assertRaises(ValueError):
            uq.run_unwelded_pick_place_harness(vial_friction_scale=0.0)
        with self.assertRaises(ValueError):
            uq.run_unwelded_pick_place_harness(vial_xy_offset_m=(0.25, 0.0))
        with self.assertRaises(ValueError):
            uq.run_unwelded_pick_place_harness(push_force_n=(float("nan"), 0.0, 0.0))
        with self.assertRaises(ValueError):
            uq.run_unwelded_pick_place_harness(push_duration_s=-0.1)

        # Run representative subset covering XY, low friction, mid-lift & mid-transport
        # nudges, combined object+nudge (both pp and v2t), and all 3 fail-closed checks.
        subset_names = {
            "pp_xy_pos8_0mm",
            "pp_friction_0p90x",
            "pp_nudge_mid_lift_pos_x_40n",
            "pp_combined_mass1p15_nudge_transport_pos_x_40n",
            "v2t_combined_mass1p15_nudge_transport_pos_x_40n",
            "fail_closed_extreme_push_112ns",
            "fail_closed_ice_friction_0p08x",
            "fail_closed_truncated_grasp",
        }
        subset_specs = [
            s for s in uq.DEFAULT_UNWELDED_GAUNTLET_SPECS if s["name"] in subset_names
        ]
        gauntlet = uq.run_unwelded_perturbation_gauntlet(trial_specs=subset_specs)
        self.assertTrue(gauntlet["passed"], gauntlet.get("failure_reasons"))
        self.assertEqual(gauntlet["schema"], uq.UNWELDED_PERTURBATION_GAUNTLET_SCHEMA)
        self.assertTrue(gauntlet["simulation_only"])
        self.assertFalse(gauntlet["physical_operation_authorized"])
        self.assertFalse(gauntlet["manufacturing_release"])
        self.assertEqual(int(gauntlet["counts"]["in_envelope_passed"]), 5)
        self.assertEqual(int(gauntlet["counts"]["in_envelope_total"]), 5)
        self.assertEqual(int(gauntlet["counts"]["out_of_envelope_failed_closed"]), 3)
        self.assertEqual(int(gauntlet["counts"]["out_of_envelope_total"]), 3)
        json.dumps(gauntlet, allow_nan=False)

        for trial in gauntlet["trials"]:
            rep = trial["report"]
            self.assertTrue(trial["check_passed"], trial["name"])
            self.assertFalse(rep["scene"]["pelvis_weld_stand"])
            self.assertFalse(rep["scene"]["pelvis_weld_equality_present"])
            self.assertFalse(rep["scene"]["external_stabilizing_wrench_used"])
            self.assertTrue(rep["controller"]["zero_moving_object_oracle"])
            self.assertTrue(rep["nan_free"])
            if trial["expected_pass"]:
                self.assertTrue(rep["passed"], rep.get("failure_reasons"))
                self.assertTrue(rep["balance"]["passed"])
                self.assertEqual(
                    int(rep["summary"]["total_hand_table_penetration_substeps"]), 0
                )
            else:
                self.assertFalse(rep["passed"])
                self.assertTrue(rep["failure_reasons"])

        # Cross-CPU bit-for-bit JSON SHA-256 determinism on combined heavy + nudge trial.
        hashes: set[str] = set()
        for cpu in ("PRESCOTT", "Zen"):
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OPENBLAS_CORETYPE"] = cpu
            code = (
                "import hashlib, json; "
                "from tools.anthro import unwelded_manipulation_qp as uq; "
                "spec = next(s for s in uq.DEFAULT_UNWELDED_GAUNTLET_SPECS "
                "if s['name'] == 'pp_combined_mass1p15_nudge_transport_pos_x_40n'); "
                "r = uq.run_unwelded_pick_place_harness(**spec['kwargs']); "
                "s = json.dumps(r, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False); "
                "print(hashlib.sha256(s.encode()).hexdigest())"
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            hashes.add(res.stdout.strip().splitlines()[-1])
        self.assertEqual(len(hashes), 1)

        # CLI routing for all 5 Milestone 19 additive modes + zero regression on --mode both.
        with (
            mock.patch.object(
                uq, "run_unwelded_perturbation_gauntlet", return_value={"schema": "m19_g_ok"}
            ) as g_spy,
            mock.patch.object(
                uq, "run_unwelded_chained_workflow_harness", return_value={"schema": "m19_c_ok"}
            ) as c_spy,
            mock.patch.object(
                uq, "run_unwelded_chained_workflow_suite", return_value={"schema": "m19_cs_ok"}
            ) as cs_spy,
            mock.patch.object(
                bsq, "run_bipedal_step_harness", return_value={"schema": "m19_bs_ok"}
            ) as bs_spy,
            mock.patch.object(
                bsq, "run_bipedal_step_suite", return_value={"schema": "m19_bss_ok"}
            ) as bss_spy,
            mock.patch.object(
                wqp, "run_workbench_reach_benchmark", return_value={"reach": True}
            ) as reach_spy,
            mock.patch.object(
                wqp, "run_workbench_manipulation_harness", return_value={"harness": True}
            ) as harness_spy,
        ):
            for mode_arg, exp_schema in (
                ("unwelded_gauntlet", "m19_g_ok"),
                ("unwelded_chained", "m19_c_ok"),
                ("unwelded_chained_suite", "m19_cs_ok"),
                ("unwelded_bipedal_step", "m19_bs_ok"),
                ("unwelded_bipedal_step_suite", "m19_bss_ok"),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    self.assertEqual(wqp.main(["--mode", mode_arg]), 0)
                self.assertEqual(json.loads(buf.getvalue())["schema"], exp_schema)
            self.assertEqual(g_spy.call_count, 1)
            self.assertEqual(c_spy.call_count, 1)
            self.assertEqual(cs_spy.call_count, 1)
            self.assertEqual(bs_spy.call_count, 1)
            self.assertEqual(bss_spy.call_count, 1)

            buf_b = io.StringIO()
            with redirect_stdout(buf_b):
                self.assertEqual(wqp.main(["--mode", "both"]), 0)
            self.assertEqual(reach_spy.call_count, 1)
            self.assertEqual(harness_spy.call_count, 1)
            self.assertEqual(
                set(json.loads(buf_b.getvalue())),
                {"reach_benchmark", "manipulation_harness"},
            )

    def test_m19_track_b_chained_loaded_tote_workflow_suite_and_determinism(self) -> None:
        import mujoco
        import numpy as np
        from tools.anthro import (
            compose_anthro_scene,
            unwelded_manipulation_qp as uq,
            workbench_reach_qp as wqp,
        )

        # Fail-closed input validation and clean reset / resync invariants.
        with self.assertRaises(ValueError):
            uq.run_unwelded_chained_workflow_harness(s1_phase_steps={"place": 2})

        chk_spec = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=True,
            include_tote=True,
            include_prop=True,
            tote_pos=uq.CHAINED_TOTE_POS,
            dynamic_props=True,
            pelvis_weld_stand=False,
        )
        chk_m = chk_spec.compile()
        chk_d = mujoco.MjData(chk_m)
        mujoco.mj_resetDataKeyframe(chk_m, chk_d, 0)
        mujoco.mj_forward(chk_m, chk_d)
        chk_topo = wqp.build_coupling_topology()
        pp_def = uq.UnweldedPickPlaceStepper(
            chk_m,
            chk_topo,
            initial_vial=chk_d.body("prop_calibration_vial").xpos.copy(),
            place_object=np.array([0.155, -0.460, 0.800], dtype=np.float64),
        )
        self.assertEqual(
            pp_def._target_com_y_offset_m, uq.DEFAULT_UNWELDED_COM_Y_OFFSET_M
        )
        pp_def._epl_boost = 0.25
        pp_def._sq_th_boost = 4.0
        pp_def._sq_ix_boost = 3.0
        pp_def._ix_contact_steps = 9
        pp_def._w_h_act = np.zeros(3, dtype=np.float64)
        pp_def._q_h_act = np.zeros(wqp.ANTHRO_NQ, dtype=np.float64)
        pp_def._q_ti_seated = np.zeros(len(pp_def.TI_NAMES), dtype=np.float64)
        pp_def.reset_state(0.0)
        self.assertEqual(pp_def._epl_boost, 0.0)
        self.assertEqual(pp_def._sq_th_boost, 0.0)
        self.assertEqual(pp_def._sq_ix_boost, 0.0)
        self.assertEqual(pp_def._ix_contact_steps, 0)
        self.assertIsNone(pp_def._w_h_act)
        self.assertIsNone(pp_def._q_h_act)
        self.assertIsNone(pp_def._q_ti_seated)

        wf_chk = uq.UnweldedChainedWorkflowStepper(chk_m, chk_topo, chk_d)
        wf_chk._s2_handoff_bound = True
        wf_chk.resync_from_data(chk_m, chk_d, global_ctrl_step=0)
        self.assertFalse(wf_chk._s2_handoff_bound)

        suite = uq.run_unwelded_chained_workflow_suite()
        self.assertTrue(suite["passed"], suite.get("failure_reasons"))
        self.assertEqual(suite["schema"], uq.UNWELDED_CHAINED_WORKFLOW_SUITE_SCHEMA)
        self.assertTrue(suite["simulation_only"])
        self.assertFalse(suite["physical_operation_authorized"])
        self.assertFalse(suite["manufacturing_release"])
        self.assertEqual(
            suite["checks"],
            {
                "nominal_chained_loaded_tote_shift": True,
                "fail_closed_truncated_stage1_grasp": True,
                "fail_closed_truncated_stage2_grasp": True,
            },
        )
        json.dumps(suite, allow_nan=False)

        nom = suite["trials"]["nominal_chained_loaded_tote_shift"]
        self.assertTrue(nom["passed"], nom.get("failure_reasons"))
        self.assertFalse(nom["scene"]["pelvis_weld_stand"])
        self.assertFalse(nom["scene"]["pelvis_weld_equality_present"])
        self.assertFalse(nom["scene"]["external_stabilizing_wrench_used"])
        self.assertFalse(nom["scene"]["attachment_or_object_qpos_rewrite_used"])
        self.assertTrue(nom["scene"]["zero_moving_object_oracle"])
        self.assertTrue(nom["scene"]["zero_simulation_reset_between_stages"])
        self.assertGreaterEqual(float(nom["scene"]["loaded_tote_total_mass_kg"]), 1.40)

        sm = nom["summary"]
        self.assertTrue(sm["stage1_grasp_acquired"])
        self.assertTrue(sm["stage1_place_inside_cavity"])
        self.assertGreaterEqual(float(sm["stage1_place_vial_upright_cosine"]), 0.95)
        self.assertEqual(int(sm["stage1_hand_tote_penetration_substeps"]), 0)
        self.assertTrue(sm["stage2_bilateral_grasp_acquired"])
        self.assertGreater(float(sm["stage2_lift_end_clearance_mm"]), 100.0)
        self.assertEqual(float(sm["stage2_hold_airborne_ratio"]), 1.0)
        self.assertGreater(float(sm["stage2_hold_min_base_corner_clearance_mm"]), 0.0)
        self.assertEqual(float(sm["stage2_shift_airborne_ratio"]), 1.0)
        self.assertGreater(float(sm["stage2_shift_min_base_corner_clearance_mm"]), 0.0)
        self.assertTrue(sm["stage2_settle_both_hands_released"])
        self.assertGreaterEqual(float(sm["final_tote_upright_cosine"]), 0.98)
        self.assertGreaterEqual(float(sm["final_vial_upright_cosine"]), 0.95)
        self.assertTrue(sm["final_vial_inside_cavity"])
        self.assertTrue(sm["final_vial_tote_supported"])
        self.assertEqual(int(sm["total_hand_table_penetration_substeps"]), 0)
        self.assertTrue(nom["balance"]["passed"])
        self.assertGreaterEqual(float(nom["balance"]["bilateral_support_ratio"]), 0.85)

        for fc_key in (
            "fail_closed_truncated_stage1_grasp",
            "fail_closed_truncated_stage2_grasp",
        ):
            fc = suite["trials"][fc_key]
            self.assertFalse(fc["passed"])
            self.assertTrue(fc["failure_reasons"])
            self.assertTrue(fc["nan_free"])

        # Cross-CPU bit-for-bit JSON SHA-256 determinism for continuous chained rollout.
        ch_hashes: set[str] = set()
        for cpu in ("PRESCOTT", "Haswell"):
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OPENBLAS_CORETYPE"] = cpu
            code = (
                "import hashlib, json; "
                "from tools.anthro import unwelded_manipulation_qp as uq; "
                "r = uq.run_unwelded_chained_workflow_harness(); "
                "s = json.dumps(r, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False); "
                "print(hashlib.sha256(s.encode()).hexdigest())"
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            ch_hashes.add(res.stdout.strip().splitlines()[-1])
        self.assertEqual(len(ch_hashes), 1)

    def test_m19_track_c_dynamic_bipedal_stepping_suite_and_determinism(self) -> None:
        from tools.anthro import bipedal_step_qp as bsq

        # Fail-closed input validation.
        with self.assertRaises(ValueError):
            bsq.run_bipedal_step_harness(mode="invalid_mode")
        with self.assertRaises(ValueError):
            bsq.run_bipedal_step_harness(num_steps=0)
        with self.assertRaises(ValueError):
            bsq.run_bipedal_step_harness(stride_scale=-0.1)
        with self.assertRaises(ValueError):
            bsq.run_bipedal_step_harness(push_force_n=(float("nan"), 0.0, 0.0))

        suite = bsq.run_bipedal_step_suite()
        self.assertTrue(suite["passed"], suite.get("failure_reasons"))
        self.assertEqual(suite["schema"], bsq.BIPEDAL_STEP_SUITE_SCHEMA)
        self.assertTrue(suite["simulation_only"])
        self.assertFalse(suite["physical_operation_authorized"])
        self.assertFalse(suite["manufacturing_release"])
        self.assertEqual(
            suite["checks"],
            {
                "nominal_4step_walk": True,
                "disturbed_4step_mid_swing_r1_6ns": True,
                "disturbed_4step_lateral_nudge_7p5ns": True,
                "fail_closed_tonic_baseline": True,
                "fail_closed_extreme_push": True,
            },
        )
        json.dumps(suite, allow_nan=False)

        for ok_key in (
            "nominal_4step_walk",
            "disturbed_4step_mid_swing_r1_6ns",
            "disturbed_4step_lateral_nudge_7p5ns",
        ):
            rep = suite["trials"][ok_key]
            self.assertTrue(rep["passed"], rep.get("failure_reasons"))
            self.assertFalse(rep["scene"]["pelvis_weld_stand"])
            self.assertFalse(rep["scene"]["pelvis_weld_equality_present"])
            self.assertFalse(rep["scene"]["external_stabilizing_wrench_used"])
            self.assertFalse(rep["scene"]["qpos_rewrite_used"])
            self.assertAlmostEqual(float(rep["scene"]["gravity_mps2"]), 9.81, places=2)
            sm = rep["summary"]
            self.assertTrue(sm["alternating_steps_verified"])
            self.assertEqual(int(sm["completed_steps"]), 4)
            self.assertGreaterEqual(float(sm["pelvis_forward_progress_m"]), 0.30)
            self.assertGreaterEqual(float(sm["com_forward_progress_m"]), 0.25)
            self.assertGreaterEqual(float(sm["min_com_z_m"]), 0.78)
            self.assertLessEqual(float(sm["max_pelvis_tilt_deg"]), 15.0)
            self.assertLessEqual(float(sm["end_com_speed_mps"]), 0.25)
            self.assertGreaterEqual(float(sm["end_r_foot_contact_n"]), 20.0)
            self.assertGreaterEqual(float(sm["end_l_foot_contact_n"]), 20.0)
            self.assertEqual(len(rep["steps"]), 4)
            for st_rec in rep["steps"]:
                self.assertTrue(st_rec["step_passed"])
                self.assertLess(float(st_rec["min_swing_contact_n"]), 5.0)
                self.assertGreaterEqual(float(st_rec["stance_support_ratio"]), 0.90)
                self.assertGreaterEqual(float(st_rec["peak_swing_clearance_mm"]), 5.0)
                self.assertGreater(float(st_rec["foot_forward_advance_m"]), 0.05)

        for fc_key in ("fail_closed_tonic_baseline", "fail_closed_extreme_push"):
            fc = suite["trials"][fc_key]
            self.assertFalse(fc["passed"])
            self.assertTrue(fc["failure_reasons"])
            self.assertTrue(fc["nan_free"])
            self.assertEqual(int(fc["summary"]["completed_steps"]), 0)

        # Cross-CPU bit-for-bit JSON SHA-256 determinism for dynamic 4-step walk.
        st_hashes: set[str] = set()
        for cpu in ("PRESCOTT", "Zen"):
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OPENBLAS_CORETYPE"] = cpu
            code = (
                "import hashlib, json; "
                "from tools.anthro import bipedal_step_qp as bsq; "
                "r = bsq.run_bipedal_step_harness(); "
                "s = json.dumps(r, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False); "
                "print(hashlib.sha256(s.encode()).hexdigest())"
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            st_hashes.add(res.stdout.strip().splitlines()[-1])
        self.assertEqual(len(st_hashes), 1)


if __name__ == "__main__":
    unittest.main()
