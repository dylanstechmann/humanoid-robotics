"""Milestone 34 verification tests: opt-in sapling_planting ergonomic scene layouts,
printable pot flange and planter funnel geometry, pot-geom crush force accounting,
and v1 bit-exact invariance.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / NumPy tests run in CI's physics job and skip cleanly when MuJoCo
or NumPy is unavailable.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.anthro import sapling_planting_qp as spp  # noqa: E402

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

M34_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py",
    REPO_ROOT / "tools" / "anthro" / "sapling_layout_sweep.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "finetune_recurrent_es.py",
    REPO_ROOT / "rl" / "heldout_eval.py",
    REPO_ROOT / "rl" / "assembly_env.py",
    REPO_ROOT / "tests" / "test_anthro_m34.py",
    REPO_ROOT / ".github" / "workflows" / "ci.yml",
    REPO_ROOT / "README.md",
    REPO_ROOT / "rl" / "README.md",
    REPO_ROOT / "docs" / "anthro-01-model-audit.md",
    REPO_ROOT / "docs" / "rl-task-suite-roadmap.md",
    REPO_ROOT / "tools" / "anthro" / "studio" / "README.md",
)

FUNNEL_GEOM_NAMES: tuple[str, ...] = (
    "planter_funnel_nx",
    "planter_funnel_px",
    "planter_funnel_ny",
    "planter_funnel_py",
)

FORBIDDEN_SETTLE_GEOMS: frozenset[str] = frozenset(
    {
        "planter_soil_bed_floor",
        "planter_wall_nx",
        "planter_wall_px",
        "planter_wall_ny",
        "planter_wall_py",
        "planter_soil_tamp_pad_l",
        "planter_soil_tamp_pad_r",
        *FUNNEL_GEOM_NAMES,
    }
)


def _compile_retry(spec_obj: Any) -> Any:
    """Compile MjSpec with brief retry on transient host-mount mesh read hiccups."""
    for attempt in range(4):
        try:
            return spec_obj.compile()
        except ValueError:
            if attempt == 3:
                raise
            time.sleep(0.05 * (attempt + 1))
    raise RuntimeError("unreachable")


class AnthroM34StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 34 tests: layout registry, helpers, hygiene, and hold-back."""

    def test_m34_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M34_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M34 file: {path}")
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".json", ".yml"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m34_layout_registry_resolve_from_policy_and_rank(self) -> None:
        layouts = spp.SAPLING_SCENE_LAYOUTS
        self.assertGreaterEqual(len(layouts), 16)
        self.assertEqual(len(spp.M34_SAPLING_LAYOUTS), 16)
        self.assertEqual(spp.DEFAULT_SAPLING_SCENE_LAYOUT, "v1")
        self.assertIn("v1", layouts)
        self.assertNotIn("ergo_t0_cylinder_plain", layouts)
        for name, item in layouts.items():
            self.assertTrue(name.isascii(), f"Non-ASCII layout name: {name!r}")
            self.assertEqual(item.name, name)
            self.assertIn(item.pot, ("cylinder", "flanged", "pinch_neck"))
            self.assertIsInstance(item.planter_funnel, bool)
            self.assertEqual(spp.resolve_sapling_scene_layout(name), item)

        with self.assertRaises(ValueError):
            spp.resolve_sapling_scene_layout("bogus")

        self.assertEqual(spp.sapling_scene_layout_from_policy({}), "v1")
        self.assertEqual(spp.sapling_scene_layout_from_policy(None), "v1")
        self.assertEqual(
            spp.sapling_scene_layout_from_policy(
                {"training_metadata": {"sapling_scene_layout": "ergo_t1_flanged_funnel"}}
            ),
            "ergo_t1_flanged_funnel",
        )
        with self.assertRaises(ValueError):
            spp.sapling_scene_layout_from_policy(
                {"training_metadata": {"sapling_scene_layout": "bogus"}}
            )

        self.assertEqual(spp.layout_change_rank("v1"), 0)
        self.assertEqual(spp.layout_change_rank("ergo_t1_cylinder_plain"), 1)
        self.assertEqual(spp.layout_change_rank("ergo_t0_flanged_plain"), 2)
        self.assertEqual(spp.layout_change_rank("ergo_t0_cylinder_funnel"), 3)
        self.assertEqual(spp.layout_change_rank("ergo_t1_flanged_plain"), 4)
        self.assertEqual(spp.layout_change_rank("ergo_t0_flanged_funnel"), 4)
        self.assertEqual(spp.layout_change_rank("ergo_t1_flanged_funnel"), 4)

    def test_m34_sweep_tool_seed_guard_and_layout_parsing(self) -> None:
        from tools.anthro import sapling_layout_sweep as sls

        self.assertGreaterEqual(len(sls.parse_layout_list("all")), 16)
        self.assertEqual(len(sls.parse_layout_list("m34")), 16)
        self.assertEqual(
            sls.parse_layout_list("v1,ergo_t0_cylinder_funnel"),
            ["v1", "ergo_t0_cylinder_funnel"],
        )
        with self.assertRaises(ValueError):
            sls.parse_layout_list("bogus")

        for forbidden_seed in (9001, 7777):
            with self.assertRaises(ValueError):
                sls.run_sweep(
                    layouts=["v1"],
                    seed=forbidden_seed,
                    trials=1,
                    include_fixed=False,
                )

        reasons = sls._derive_failure_reasons(
            {
                "passed": False,
                "nan_free": True,
                "max_lift_mm": 10.0,
                "xy_err_mm": 50.0,
                "z_err_mm": 0.0,
                "upright_cos": 1.0,
                "peak_rb_n": 90.0,
                "tamp_l": 1,
                "tamp_r": 1,
                "crouch_mm": 13.0,
                "min_pelvis_z_m": 0.9,
                "end_pelvis_tilt_deg": 1.0,
                "peak_tether_tension_n": 0.0,
                "non_rubber_floor_contacts": 0,
            },
            covering="elastomer_rubber",
        )
        self.assertIn("insufficient_lift", reasons)
        self.assertIn("outside_cavity_xy", reasons)
        self.assertIn("rootball_crush_gt_85n", reasons)

    def test_m34_phase1_holdback_state(self) -> None:
        # M34 shipped phase-1 plumbing before M35 promoted sapling_planting; verify
        # that if present, the promoted policy carries a matching parity fixture.
        held_pol = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "assembly"
            / "trained_sapling_planting_gru_colab.json"
        )
        if held_pol.exists():
            held_fix = held_pol.with_name(f"{held_pol.stem}_parity_fixture.json")
            self.assertTrue(held_fix.exists(), "Promoted sapling policy missing parity fixture")


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("numpy") is not None,
    "MuJoCo 4.1.0 and NumPy required for M34 physics tests",
)
class AnthroM34MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 verification of all 16 sapling layouts and v1 invariance."""

    def test_all_16_layouts_compile_settle_and_geom_invariants(self) -> None:
        import mujoco
        import numpy as np

        from tools.anthro import (
            compose_anthro_scene,
            env_covering_suite as ecs,
        )

        wb_z = float(compose_anthro_scene.WORKBENCH_SURFACE_Z)
        px, py = (float(spp.PLANTER_BOX_XY[0]), float(spp.PLANTER_BOX_XY[1]))

        for lname in spp.M34_SAPLING_LAYOUTS:
            layout = spp.SAPLING_SCENE_LAYOUTS[lname]
            spec, meta = spp.build_sapling_planting_scene_spec(
                gravity_g=1.0,
                covering="elastomer_rubber",
                scene_layout=lname,
                lod="lod0",
            )
            self.assertEqual(meta["scene_layout"], lname)
            m = _compile_retry(spec)
            ecs.apply_non_bio_covering_and_gravity(
                m, covering="elastomer_rubber", gravity_g=1.0
            )
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)

            # Flange geom present iff flanged; pot_gids length 1 (cylinder) vs 2 (flanged).
            flange_gid = int(
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sapling_pot_flange_col")
            )
            pot_gids = spp.sapling_pot_geom_ids(m)
            if layout.pot == "flanged":
                self.assertGreaterEqual(flange_gid, 0, f"Missing flange geom in {lname}")
                self.assertIn(flange_gid, pot_gids)
                self.assertEqual(len(pot_gids), 2, f"Expected 2 pot geoms in {lname}")
            else:
                self.assertEqual(flange_gid, -1, f"Unexpected flange geom in {lname}")
                self.assertEqual(len(pot_gids), 1, f"Expected 1 pot geom in {lname}")

            # Funnel geoms present iff planter_funnel, with all 8 box corners within 0.090 m.
            for fname in FUNNEL_GEOM_NAMES:
                fgid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, fname))
                if layout.planter_funnel:
                    self.assertGreaterEqual(fgid, 0, f"Missing {fname} in {lname}")
                    center = d.geom_xpos[fgid].copy()
                    rot = d.geom_xmat[fgid].reshape(3, 3)
                    sz = m.geom_size[fgid]
                    max_dx = 0.0
                    max_dy = 0.0
                    for sx in (-1.0, 1.0):
                        for sy in (-1.0, 1.0):
                            for sz_s in (-1.0, 1.0):
                                corner = center + rot @ np.array(
                                    [sx * sz[0], sy * sz[1], sz_s * sz[2]],
                                    dtype=np.float64,
                                )
                                max_dx = max(max_dx, abs(float(corner[0]) - px))
                                max_dy = max(max_dy, abs(float(corner[1]) - py))
                    self.assertLess(
                        max_dx,
                        0.090,
                        f"{fname} x-extent {max_dx:.5f} >= 0.090 in {lname}",
                    )
                    self.assertLess(
                        max_dy,
                        0.090,
                        f"{fname} y-extent {max_dy:.5f} >= 0.090 in {lname}",
                    )
                else:
                    self.assertEqual(fgid, -1, f"Unexpected {fname} in {lname}")

            # 0.5 s tonic settle: sapling stays upright on workbench with zero illegal contacts.
            sap_bid = int(m.body(spp.SAPLING_BODY_NAME).id)
            d.ctrl[:] = 0.05
            for _ in range(250):
                mujoco.mj_step(m, d)
                for ci in range(int(d.ncon)):
                    con = d.contact[ci]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 in pot_gids or g2 in pot_gids:
                        other = g2 if g1 in pot_gids else g1
                        other_name = mujoco.mj_id2name(
                            m, mujoco.mjtObj.mjOBJ_GEOM, other
                        ) or ""
                        self.assertNotIn(
                            other_name,
                            FORBIDDEN_SETTLE_GEOMS,
                            f"Illegal settle contact {other_name!r} in {lname}",
                        )
            sap_pos = d.body(sap_bid).xpos.copy()
            sap_up = float(d.body(sap_bid).xmat.reshape(3, 3)[2, 2])
            self.assertLess(
                abs(float(sap_pos[2]) - wb_z),
                0.003,
                f"Sapling z drift {float(sap_pos[2]) - wb_z:.5f} in {lname}",
            )
            self.assertGreaterEqual(
                sap_up,
                0.999,
                f"Sapling tilted during settle ({sap_up:.5f}) in {lname}",
            )

    def test_v1_explicit_equals_default_300_step_qp_rollout(self) -> None:
        import mujoco
        import numpy as np

        from tools.anthro import (
            env_covering_suite as ecs,
            workbench_reach_qp as wqp,
        )

        def _run_300(explicit_v1: bool) -> Any:
            kwargs: dict[str, Any] = {
                "gravity_g": 1.0,
                "covering": "elastomer_rubber",
                "lod": "lod0",
            }
            if explicit_v1:
                kwargs["scene_layout"] = "v1"
            spec, _ = spp.build_sapling_planting_scene_spec(**kwargs)
            m = _compile_retry(spec)
            ecs.apply_non_bio_covering_and_gravity(
                m, covering="elastomer_rubber", gravity_g=1.0
            )
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            ctrl = spp.UnweldedSaplingPlantingController(
                m,
                wqp.build_coupling_topology(),
                data_ref=d,
                covering="elastomer_rubber",
                gravity_g=1.0,
            )
            ctrl.reset(0.05, 0.0)
            dt_ctrl = float(m.opt.timestep) * 5
            for k in range(300):
                u, _ = ctrl.compute_ctrl(m, d, ctrl_step=k, dt_ctrl=dt_ctrl)
                d.ctrl[: wqp.ANTHRO_NU] = u
                for _ in range(5):
                    mujoco.mj_step(m, d)
            return d.qpos.copy()

        q_default = _run_300(False)
        q_explicit = _run_300(True)
        max_diff = float(np.max(np.abs(q_default - q_explicit)))
        self.assertEqual(max_diff, 0.0, f"v1 default vs explicit drift: {max_diff}")


if __name__ == "__main__":
    unittest.main()
