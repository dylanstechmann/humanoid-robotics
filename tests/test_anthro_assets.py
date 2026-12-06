"""Acceptance tests for Anthro-01 model audit, calibration_tote, and MjSpec composer (R2).

Stdlib tests execute under ``PYTHONPATH=src python3 -B -m unittest discover -s tests``
with zero third-party dependencies. MuJoCo 4.1.0 tests run automatically whenever
``mujoco`` and ``numpy`` are importable.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    from tools.anthro.compose_anthro_scene import (
        DEFAULT_PHYSICS_XML,
        DEFAULT_TOTE_XML,
        build_anthro_visual_spec,
        write_composed_xml,
    )

    HAS_MUJOCO = True
except ImportError:
    mujoco = None
    np = None
    DEFAULT_PHYSICS_XML = (
        REPO_ROOT / "robots" / "anthro-01" / "model" / "anthro01_physics.xml"
    )
    DEFAULT_TOTE_XML = (
        REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_tote" / "model.xml"
    )
    build_anthro_visual_spec = None
    write_composed_xml = None
    HAS_MUJOCO = False

AUDIT_DOC_PATH = REPO_ROOT / "docs" / "anthro-01-model-audit.md"
WORKBENCH_BUILDER_PATH = REPO_ROOT / "tools" / "anthro" / "build_anthro_workbench_asset.py"
COMPOSER_PATH = REPO_ROOT / "tools" / "anthro" / "compose_anthro_scene.py"
TOTE_DIR = REPO_ROOT / "robots" / "anthro-01" / "assets" / "calibration_tote"
TOTE_XML_PATH = TOTE_DIR / "model.xml"
TOTE_MESHES_DIR = TOTE_DIR / "meshes"
TOTE_TEXTURES_DIR = TOTE_DIR / "textures"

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


if __name__ == "__main__":
    unittest.main()
