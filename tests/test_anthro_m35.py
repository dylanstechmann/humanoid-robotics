"""Milestone 35 verification tests: printable PETG pinch-neck nursery pot,
4.5-deg tapered octagonal planting well, nursery_v2 zero-oracle teacher,
Gate 1 sweep receipt, 9/9 (100%) promoted zero-QP recurrent policies (including
sapling_planting 2-skill hierarchical GRU), MuJoCo Studio Preset #31 with
<= 1e-12 cross-handoff SimHistory parity, and 16-clip <= 250 KiB showcase bundle.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / NumPy tests run in CI's physics job and skip cleanly when MuJoCo
or NumPy is unavailable.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import time
import types
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import recurrent_actor as ra  # noqa: E402
from tools.anthro import (  # noqa: E402
    export_showcase_clips as esc,
    promote_recurrent_policy as prp,
    sapling_layout_sweep as sls,
    sapling_planting_qp as spp,
)

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

ALL_9_PROMOTED_RECURRENT_POLICIES: tuple[str, ...] = (
    "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json",
    "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json",
    "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json",
    "robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json",
)

M35_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py",
    REPO_ROOT / "tools" / "anthro" / "sapling_layout_sweep.py",
    REPO_ROOT / "tools" / "anthro" / "export_showcase_clips.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "experiments" / "sapling_layout_sweep_m35.json",
    REPO_ROOT
    / "robots"
    / "anthro-01"
    / "policies"
    / "assembly"
    / "trained_sapling_planting_gru_colab.json",
    REPO_ROOT
    / "robots"
    / "anthro-01"
    / "policies"
    / "assembly"
    / "trained_sapling_planting_gru_colab_parity_fixture.json",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "motion-clips.json",
    REPO_ROOT / "tests" / "test_anthro_m35.py",
    REPO_ROOT / ".github" / "workflows" / "ci.yml",
    REPO_ROOT / "README.md",
    REPO_ROOT / "rl" / "README.md",
    REPO_ROOT / "docs" / "anthro-01-model-audit.md",
    REPO_ROOT / "docs" / "rl-task-suite-roadmap.md",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "README.md",
    REPO_ROOT / "tools" / "anthro" / "studio" / "README.md",
)


def _load_studio_messages_stdlib() -> Any:
    """Load tools.anthro.studio.messages in pure stdlib without requiring mujoco.studio."""
    msg_path = REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py"
    if "tools.anthro.studio.messages" in sys.modules:
        return sys.modules["tools.anthro.studio.messages"]

    saved = {
        k: sys.modules.get(k)
        for k in ("mujoco", "mujoco.studio", "mujoco.studio.messages")
    }
    try:
        if "mujoco.studio.messages" not in sys.modules:
            mj = types.ModuleType("mujoco")
            st = types.ModuleType("mujoco.studio")
            ms = types.ModuleType("mujoco.studio.messages")
            ms.Snapshot = object  # type: ignore[attr-defined]
            ms.Event = object  # type: ignore[attr-defined]
            sys.modules.setdefault("mujoco", mj)
            sys.modules["mujoco.studio"] = st
            sys.modules["mujoco.studio.messages"] = ms
        spec = importlib.util.spec_from_file_location(
            "anthro_studio_messages_m35_stdlib", msg_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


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


class AnthroM35StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 35 verification (zero MuJoCo/NumPy required)."""

    def test_m35_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M35_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M35 file: {path}")
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".json", ".yml"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m35_22_layouts_teacher_profiles_and_sweep_tool(self) -> None:
        self.assertEqual(len(spp.M34_SAPLING_LAYOUTS), 16)
        self.assertEqual(len(spp.M35_SAPLING_LAYOUTS), 6)
        self.assertEqual(len(spp.SAPLING_SCENE_LAYOUTS), 22)
        self.assertEqual(spp.DEFAULT_SAPLING_SCENE_LAYOUT, "v1")
        self.assertEqual(spp.DEFAULT_SAPLING_TEACHER_PROFILE, "v1")
        self.assertIn("v1", spp.VALID_SAPLING_TEACHER_PROFILES)
        self.assertIn("nursery_v2", spp.VALID_SAPLING_TEACHER_PROFILES)

        win = spp.resolve_sapling_scene_layout("ergo_t0_pinch24_well")
        self.assertEqual(win.pot, "pinch_neck")
        self.assertTrue(win.planting_well)
        self.assertFalse(win.planter_funnel)
        self.assertAlmostEqual(float(win.neck_radius_m or 0.0), 0.024, places=6)

        self.assertEqual(spp.resolve_sapling_teacher_profile("v1"), "v1")
        self.assertEqual(spp.resolve_sapling_teacher_profile("nursery_v2"), "nursery_v2")
        with self.assertRaises(ValueError):
            spp.resolve_sapling_teacher_profile("bogus_profile")

        self.assertEqual(len(sls.parse_layout_list("m34")), 16)
        self.assertEqual(len(sls.parse_layout_list("m35")), 7)
        self.assertEqual(len(sls.parse_layout_list("all")), 22)
        self.assertEqual(len(spp.PLANTING_WELL_GEOM_NAMES), 16)
        for gname in spp.PLANTING_WELL_GEOM_NAMES:
            self.assertIn(gname, sls.FORBIDDEN_SETTLE_GEOMS)

        for forbidden_seed in (9001, 7777):
            with self.assertRaises(ValueError):
                sls.run_sweep(
                    layouts=["ergo_t0_pinch24_well"],
                    seed=forbidden_seed,
                    trials=1,
                    include_fixed=False,
                    teacher_profile="nursery_v2",
                )

    def test_m35_gate1_sweep_receipt_schema_and_pass(self) -> None:
        receipt_path = REPO_ROOT / "experiments" / "sapling_layout_sweep_m35.json"
        raw = receipt_path.read_text(encoding="ascii")
        rec = json.loads(raw)
        self.assertEqual(
            rec["schema"], "humanoid-robotics/sapling-layout-sweep-m35-receipt/1"
        )
        self.assertTrue(rec["simulation_only"])
        self.assertFalse(rec["physical_operation_authorized"])
        self.assertFalse(rec["manufacturing_release"])
        self.assertFalse(rec["protective_functions_qualified"])
        self.assertFalse(rec["wood_used"])
        self.assertFalse(rec["bioprinted_skin_used"])
        self.assertTrue(rec["gate1_passed"])
        self.assertEqual(rec["selected_layout"], "ergo_t0_pinch24_well")
        self.assertEqual(rec["teacher_profile"], "nursery_v2")
        self.assertNotIn(9001, (rec["stage_a_seed"], rec["stage_b_seed"]))
        self.assertNotIn(7777, (rec["stage_a_seed"], rec["stage_b_seed"]))
        win_comb = rec["combined_qualifiers"]["ergo_t0_pinch24_well"]
        self.assertGreaterEqual(int(win_comb["combined_passed"]), 42)
        self.assertEqual(int(win_comb["combined_total"]), 48)
        self.assertTrue(win_comb["gate1_passed"])
        win_fix = rec["stage_a_summary"]["ergo_t0_pinch24_well"]["fixed_summary"]
        self.assertEqual(int(win_fix["canonical_passed"]), 3)
        self.assertTrue(win_fix["mars_passed"])
        self.assertTrue(win_fix["blocked_rejected"])

    def test_m35_all_9_of_9_promoted_policies_hygiene_and_stdlib_parity(self) -> None:
        self.assertEqual(len(ALL_9_PROMOTED_RECURRENT_POLICIES), 9)
        for rel in ALL_9_PROMOTED_RECURRENT_POLICIES:
            pol_path = REPO_ROOT / rel
            fix_path = pol_path.with_name(f"{pol_path.stem}_parity_fixture.json")
            self.assertTrue(pol_path.exists(), f"Missing promoted policy: {rel}")
            self.assertTrue(fix_path.exists(), f"Missing parity fixture: {fix_path.name}")
            raw_pol = pol_path.read_text(encoding="ascii")
            pol = json.loads(raw_pol)
            self.assertEqual(
                prp.validate_policy_hygiene_stdlib(raw_pol, pol),
                [],
                f"Hygiene failure on {pol_path.name}",
            )
            self.assertTrue(pol["simulation_only"])
            self.assertFalse(pol["physical_operation_authorized"])
            self.assertFalse(pol["manufacturing_release"])
            self.assertFalse(pol["protective_functions_qualified"])
            self.assertFalse(pol["wood_used"])
            self.assertFalse(pol["bioprinted_skin_used"])

            fix = json.loads(fix_path.read_text(encoding="ascii"))
            self.assertTrue(fix["simulation_only"])
            self.assertFalse(fix["physical_operation_authorized"])
            self.assertLess(float(fix["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)
            if pol_path.name == "trained_sapling_planting_gru_colab.json":
                # Full 16-step pure-Python replay across all promoted policies is
                # centralized in tests/test_anthro_m36.py to keep stdlib CI fast.
                err = ra.verify_hierarchical_recurrent_parity_fixture_stdlib(pol, fix)
                self.assertLess(err, 1.0e-5, f"Stdlib parity drift on {pol_path.name}: {err}")

        sap_pol = json.loads(
            (
                REPO_ROOT
                / "robots"
                / "anthro-01"
                / "policies"
                / "assembly"
                / "trained_sapling_planting_gru_colab.json"
            ).read_text(encoding="ascii")
        )
        self.assertTrue(ra.is_hierarchical_recurrent_policy(sap_pol))
        self.assertEqual(int(sap_pol["handoff_step"]), 1070)
        self.assertEqual(
            spp.sapling_scene_layout_from_policy(sap_pol), "ergo_t0_pinch24_well"
        )

    def test_m35_studio_preset31_and_16_clip_showcase_bundle(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 31)
        self.assertGreaterEqual(len(msg.NEURAL_TASK_MODES), 9)
        self.assertIn("unwelded_sapling_planting_neural", msg.WORKBENCH_PRESETS)
        self.assertIn("physics_unwelded_sapling_planting_neural", msg.PLAY_MODES)
        self.assertIn("physics_unwelded_sapling_planting_neural", msg.NEURAL_TASK_MODES)
        self.assertIn("physics_unwelded_sapling_planting_neural", msg.ASSEMBLY_MODES)
        self.assertEqual(
            msg.WORKBENCH_PRESET_SPECS["unwelded_sapling_planting"]["sapling_scene_layout"],
            "v1",
        )
        self.assertEqual(
            msg.WORKBENCH_PRESET_SPECS["unwelded_sapling_planting_neural"][
                "sapling_scene_layout"
            ],
            "ergo_t0_pinch24_well",
        )
        snap = msg.PlaybackStateSnapshot()
        self.assertEqual(snap.sapling_scene_layout, "v1")

        ntc_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py"
        ).read_text(encoding="ascii")
        self.assertIn('"sapling_planting"', ntc_src)
        self.assertIn("trained_sapling_planting_gru_colab.json", ntc_src)

        self.assertIn("sapling_planting_tamp", esc.REQUIRED_CLIP_IDS)
        self.assertIn("sapling_planting_gru", esc.REQUIRED_CLIP_IDS)
        self.assertGreaterEqual(len(esc.REQUIRED_CLIP_IDS), 16)
        sc_path = esc.DEFAULT_SHOWCASE_PATH
        sc_bytes = sc_path.read_bytes()
        sc_text = sc_bytes.decode("ascii")
        sc_bundle = json.loads(sc_text)
        summary = esc.validate_showcase_clips_bundle(
            sc_bundle, raw_bytes=len(sc_bytes), raw_text=sc_text
        )
        self.assertTrue(summary["valid"])
        self.assertGreaterEqual(int(summary["clip_count"]), 16)
        self.assertLessEqual(int(summary["size_bytes"]), esc.MAX_BUNDLE_BYTES)
        self.assertTrue(summary["clips"]["sapling_planting_tamp"]["passed"])
        self.assertTrue(summary["clips"]["sapling_planting_gru"]["passed"])
        gru_clip = next(
            c for c in sc_bundle["clips"] if c["clip_id"] == "sapling_planting_gru"
        )
        self.assertEqual(
            gru_clip["metrics"]["sapling_scene_layout"], "ergo_t0_pinch24_well"
        )
        # F1 regression: authoritative hand-only summed crush & filtered tamp metrics.
        self.assertAlmostEqual(
            float(gru_clip["metrics"]["peak_rootball_n"]), 58.2, places=2
        )
        self.assertLessEqual(float(gru_clip["metrics"]["peak_tamp_n"]), 80.0)
        self.assertEqual(int(gru_clip["metrics"]["tamp_l"]), 1350)
        self.assertEqual(int(gru_clip["metrics"]["tamp_r"]), 888)
        self.assertLessEqual(
            float(gru_clip["metrics"]["upright_recovery_err_mm"]), 22.0
        )

    def test_m35_suite_trials_propagate_scene_layout_and_teacher_profile(self) -> None:
        trials = spp.default_sapling_planting_suite_trials(
            scene_layout="ergo_t0_pinch24_well",
            teacher_profile="nursery_v2",
        )
        self.assertEqual(len(trials), 6)
        for tr in trials:
            self.assertEqual(tr.scene_layout, "ergo_t0_pinch24_well")
            self.assertEqual(tr.teacher_profile, "nursery_v2")
        with self.assertRaises(ValueError):
            spp.default_sapling_planting_suite_trials(scene_layout="invalid_layout")
        with self.assertRaises(ValueError):
            spp.default_sapling_planting_suite_trials(teacher_profile="invalid_profile")


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("numpy") is not None,
    "MuJoCo 4.1.0 and NumPy required for M35 physics tests",
)
class AnthroM35MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 verification of M35 layouts, nursery_v2, and Studio Preset #31."""

    def test_m35_pinch_neck_and_planting_well_compile_settle_and_crush_invariants(
        self,
    ) -> None:
        import mujoco
        import numpy as np

        from tools.anthro import compose_anthro_scene, env_covering_suite as ecs

        wb_z = float(compose_anthro_scene.WORKBENCH_SURFACE_Z)
        px, py = (float(spp.PLANTER_BOX_XY[0]), float(spp.PLANTER_BOX_XY[1]))

        v1_spec, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=1.0, covering="elastomer_rubber", scene_layout="v1", lod="lod0"
        )
        v1_m = _compile_retry(v1_spec)
        v1_sap_mass = float(v1_m.body_mass[int(v1_m.body(spp.SAPLING_BODY_NAME).id)])

        for lname in spp.M35_SAPLING_LAYOUTS:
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

            # Neck collision geom must exist and be included in sapling_pot_geom_ids.
            neck_gid = int(
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sapling_pot_neck_col")
            )
            pot_gids = spp.sapling_pot_geom_ids(m)
            self.assertGreaterEqual(neck_gid, 0, f"Missing neck geom in {lname}")
            self.assertIn(neck_gid, pot_gids)
            self.assertEqual(len(pot_gids), 2, f"Expected 2 pot geoms in {lname}")
            sap_mass = float(m.body_mass[int(m.body(spp.SAPLING_BODY_NAME).id)])
            self.assertAlmostEqual(sap_mass, v1_sap_mass, places=5)

            # Well geoms present iff planting_well, all corners strictly < 0.088 m.
            for wname in spp.PLANTING_WELL_GEOM_NAMES:
                wgid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, wname))
                if layout.planting_well:
                    self.assertGreaterEqual(wgid, 0, f"Missing {wname} in {lname}")
                    center = d.geom_xpos[wgid].copy()
                    rot = d.geom_xmat[wgid].reshape(3, 3)
                    sz = m.geom_size[wgid]
                    for sx in (-1.0, 1.0):
                        for sy in (-1.0, 1.0):
                            for sz_s in (-1.0, 1.0):
                                corner = center + rot @ np.array(
                                    [sx * sz[0], sy * sz[1], sz_s * sz[2]],
                                    dtype=np.float64,
                                )
                                self.assertLess(
                                    abs(float(corner[0]) - px),
                                    0.088,
                                    f"{wname} x corner >= 0.088 in {lname}",
                                )
                                self.assertLess(
                                    abs(float(corner[1]) - py),
                                    0.088,
                                    f"{wname} y corner >= 0.088 in {lname}",
                                )
                else:
                    self.assertEqual(wgid, -1, f"Unexpected {wname} in {lname}")

            # 0.5 s tonic settle: upright >= 0.999, zero forbidden contacts.
            sap_bid = int(m.body(spp.SAPLING_BODY_NAME).id)
            d.ctrl[:] = 0.05
            for _ in range(250):
                mujoco.mj_step(m, d)
                for ci in range(int(d.ncon)):
                    con = d.contact[ci]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 in pot_gids or g2 in pot_gids:
                        other = g2 if g1 in pot_gids else g1
                        other_name = (
                            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                        )
                        self.assertNotIn(
                            other_name,
                            sls.FORBIDDEN_SETTLE_GEOMS,
                            f"Illegal settle contact {other_name!r} in {lname}",
                        )
            sap_pos = d.body(sap_bid).xpos.copy()
            sap_up = float(d.body(sap_bid).xmat.reshape(3, 3)[2, 2])
            self.assertLess(abs(float(sap_pos[2]) - wb_z), 0.003)
            self.assertGreaterEqual(sap_up, 0.999)

    def test_m35_nursery_v2_nominal_pass_and_blocked_cavity_reject(self) -> None:
        nom = spp.run_sapling_planting_trial(
            spp.SaplingPlantingTrialSpec(
                name="m35_nom_test",
                gravity_g=1.0,
                covering="elastomer_rubber",
                scene_layout="ergo_t0_pinch24_well",
                teacher_profile="nursery_v2",
            )
        )
        self.assertTrue(nom["passed"], f"nursery_v2 nominal failed: {nom}")
        self.assertLessEqual(float(nom["peak_rootball_hand_force_n"]), 85.0)
        self.assertLessEqual(float(nom["cavity_xy_err_mm"]), 36.0)
        self.assertGreaterEqual(float(nom["stem_upright_cos"]), 0.96)

        blk = spp.run_sapling_planting_trial(
            spp.SaplingPlantingTrialSpec(
                name="m35_blk_test",
                gravity_g=1.0,
                covering="elastomer_rubber",
                cavity_blocked=True,
                expect_pass=False,
                scene_layout="ergo_t0_pinch24_well",
                teacher_profile="nursery_v2",
            )
        )
        self.assertFalse(blk["passed"], "Blocked cavity must reject cleanly")

    def test_m35_studio_preset31_scene_switch_and_cross_handoff_scrub_parity(
        self,
    ) -> None:
        if importlib.util.find_spec("mujoco.studio") is None:
            self.skipTest("mujoco.studio required for Studio SimPlugin scrub parity test")

        import mujoco
        import numpy as np

        from tools.anthro.studio import messages as user_messages, sim_plugin

        class _StubHandle:
            def __init__(self) -> None:
                self.model: Any = None
                self.data: Any = None
                self.reloads: int = 0
                self.snaps: list[Any] = []

            def reload(self) -> None:
                self.reloads += 1

            def dispatch(self, _ev: Any) -> None:
                pass

            def send_to_viewer(self, snap: Any) -> None:
                self.snaps.append(snap)

        plug = sim_plugin.AnthroSimPlugin()
        plug.lod = "lod0"
        stub = _StubHandle()
        plug.handle = stub  # type: ignore[assignment]

        # Start on QP Preset #30 (v1), then switch to Neural Preset #31 (ergo_t0_pinch24_well).
        plug.on_apply_preset(
            user_messages.ApplyPresetEvent(preset="unwelded_sapling_planting")
        )
        self.assertEqual(plug.sapling_scene_layout, "v1")
        reloads_before = stub.reloads

        plug.on_apply_preset(
            user_messages.ApplyPresetEvent(preset="unwelded_sapling_planting_neural")
        )
        self.assertEqual(plug.sapling_scene_layout, "ergo_t0_pinch24_well")
        self.assertEqual(plug.play_mode, "physics_unwelded_sapling_planting_neural")
        self.assertGreater(
            stub.reloads,
            reloads_before,
            "Switching v1 -> ergo_t0_pinch24_well must trigger scene reload",
        )

        spec = plug._build_spec()
        m = _compile_retry(spec)
        d = mujoco.MjData(m)
        stub.model = m
        stub.data = d
        plug.on_post_model(
            types.SimpleNamespace(
                model=m, data=d, path="unwelded_sapling_planting_neural"
            )
        )
        self.assertGreaterEqual(
            int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sapling_pot_neck_col")),
            0,
        )
        self.assertGreaterEqual(
            int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "planter_well_seg_0")),
            0,
        )
        self.assertTrue(stub.snaps)
        self.assertEqual(stub.snaps[-1].sapling_scene_layout, "ergo_t0_pinch24_well")
        self.assertEqual(stub.snaps[-1].controller_kind, "neural_hierarchical_gru")

        # Full Studio event loop through handoff_step=1070 with on-grid & mid-hold scrub parity.
        state_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        state_size = int(mujoco.mj_stateSize(m, state_spec))
        buf_ongrid = np.zeros(state_size, dtype=np.float64)
        buf_midhold = np.zeros(state_size, dtype=np.float64)
        qpos_at_5400: Any = None
        skill_before: str = ""
        skill_after: str = ""

        for sub_k in range(1650 * 5):
            if sub_k == 5340:
                mujoco.mj_getState(m, d, buf_ongrid, state_spec)
            if sub_k == 5343:
                mujoco.mj_getState(m, d, buf_midhold, state_spec)
            ev = types.SimpleNamespace(model=m, data=d)
            plug.on_pre_step(ev)
            mujoco.mj_step(m, d)
            plug.on_post_step(ev)
            assert plug._asm_controller is not None
            if sub_k == 1069 * 5:
                skill_before = str(plug._asm_controller.last_info.get("active_skill", ""))
            if sub_k == 1070 * 5:
                skill_after = str(plug._asm_controller.last_info.get("active_skill", ""))
            if sub_k == 5400:
                qpos_at_5400 = d.qpos.copy()

        self.assertEqual(skill_before, "stage1")
        self.assertEqual(skill_after, "stage2")
        self.assertEqual(stub.snaps[-1].assembly_status, "stage2")
        sap_pos = d.body(spp.SAPLING_BODY_NAME).xpos
        px, py = spp.PLANTER_BOX_XY
        xy_err_mm = 1000.0 * float(
            np.hypot(float(sap_pos[0]) - float(px), float(sap_pos[1]) - float(py))
        )
        self.assertLessEqual(xy_err_mm, 36.0, f"Studio sapling xy_err_mm={xy_err_mm}")
        self.assertGreaterEqual(float(d.body(spp.SAPLING_BODY_NAME).xmat[8]), 0.96)
        self.assertLessEqual(float(stub.snaps[-1].assembly_tether_tension_n), 1.0)

        # Scrub backward to mid-hold (5343) and on-grid (5340) before handoff, then resume to 5400.
        from mujoco.studio import sim_history as studio_hist

        assert qpos_at_5400 is not None
        for label, sub_start, buf in (
            ("mid_hold", 5343, buf_midhold),
            ("on_grid", 5340, buf_ongrid),
        ):
            assert plug._asm_monitor is not None
            mon_before = plug._asm_monitor.summary()
            mujoco.mj_setState(m, d, buf, state_spec)
            mujoco.mj_forward(m, d)
            plug.on_sim_history_scrub(studio_hist.SimHistorySnapshot())
            self.assertEqual(
                plug._asm_monitor.summary(),
                mon_before,
                f"Paused neural scrub ({label}) must not mutate SafetyRigMonitor accumulators",
            )
            plug._paused = False
            for _ in range(sub_start, 5401):
                ev = types.SimpleNamespace(model=m, data=d)
                plug.on_pre_step(ev)
                mujoco.mj_step(m, d)
                plug.on_post_step(ev)
            q_err = float(np.max(np.abs(d.qpos - qpos_at_5400)))
            self.assertLessEqual(
                q_err, 1.0e-12, f"Cross-handoff {label} scrub drift: {q_err}"
            )

    def test_m35_distill_assembly_rejects_nursery_v2_on_modular_assembly(self) -> None:
        from rl import distill_assembly_policy as dap

        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="modular_plastic_assembly",
                sapling_teacher_profile="nursery_v2",
            )

    def test_m35_studio_play_mode_and_scene_options_reconciliation(self) -> None:
        import mujoco
        import numpy as np
        from tools.anthro.studio import messages as user_messages
        from tools.anthro.studio import sim_plugin

        class _StubHandle:
            def __init__(self) -> None:
                self.model: Any = None
                self.data: Any = None
                self.reloads: int = 0
                self.snaps: list[Any] = []

            def reload(self) -> None:
                self.reloads += 1

            def dispatch(self, _ev: Any) -> None:
                pass

            def send_to_viewer(self, snap: Any) -> None:
                self.snaps.append(snap)

        def _reload_into_stub(plug_inst: Any, stub_inst: _StubHandle) -> tuple[Any, Any]:
            spec = plug_inst._build_spec()
            mod = _compile_retry(spec)
            dat = mujoco.MjData(mod)
            stub_inst.model = mod
            stub_inst.data = dat
            plug_inst.on_post_model(
                types.SimpleNamespace(model=mod, data=dat, path="reloaded")
            )
            return mod, dat

        plug = sim_plugin.AnthroSimPlugin()
        plug.lod = "lod0"
        stub = _StubHandle()
        plug.handle = stub  # type: ignore[assignment]

        # 1. kinematic_stand -> SetPlayModeEvent(sapling neural) auto-loads Preset #31.
        _reload_into_stub(plug, stub)
        reloads_0 = stub.reloads
        plug.on_set_play_mode(
            user_messages.SetPlayModeEvent(
                play_mode="physics_unwelded_sapling_planting_neural"
            )
        )
        self.assertEqual(plug.assembly_scene, "sapling_planting")
        self.assertEqual(plug.sapling_scene_layout, "ergo_t0_pinch24_well")
        self.assertEqual(plug.play_mode, "physics_unwelded_sapling_planting_neural")
        self.assertGreater(stub.reloads, reloads_0)
        m, d = _reload_into_stub(plug, stub)
        for _ in range(10):
            ev = types.SimpleNamespace(model=m, data=d)
            plug.on_pre_step(ev)
            mujoco.mj_step(m, d)
            plug.on_post_step(ev)
        self.assertEqual(stub.snaps[-1].controller_kind, "neural_hierarchical_gru")

        # 2. Preset #31 -> SetPlayModeEvent(sapling QP) auto-reverts layout to v1.
        reloads_1 = stub.reloads
        plug.on_set_play_mode(
            user_messages.SetPlayModeEvent(
                play_mode="physics_unwelded_sapling_planting_qp"
            )
        )
        self.assertEqual(plug.sapling_scene_layout, "v1")
        self.assertEqual(plug.play_mode, "physics_unwelded_sapling_planting_qp")
        self.assertGreater(stub.reloads, reloads_1)

        # 3. Preset #30 (v1) -> SetPlayModeEvent(sapling neural) auto-switches to ergo_t0_pinch24_well.
        reloads_2 = stub.reloads
        plug.on_set_play_mode(
            user_messages.SetPlayModeEvent(
                play_mode="physics_unwelded_sapling_planting_neural"
            )
        )
        self.assertEqual(plug.sapling_scene_layout, "ergo_t0_pinch24_well")
        self.assertGreater(stub.reloads, reloads_2)
        _reload_into_stub(plug, stub)

        # 4. Preset #31 -> SetSceneOptionsEvent cleanly falls back play_mode without KeyError.
        reloads_3 = stub.reloads
        plug.on_set_scene_options(
            user_messages.SetSceneOptionsEvent(covering="printed_polymer")
        )
        self.assertEqual(plug.assembly_scene, "")
        self.assertEqual(plug.sapling_scene_layout, "v1")
        self.assertEqual(plug.play_mode, "kinematic_play")
        self.assertGreater(stub.reloads, reloads_3)
        m_bare, d_bare = _reload_into_stub(plug, stub)
        for _ in range(5):
            ev = types.SimpleNamespace(model=m_bare, data=d_bare)
            plug.on_pre_step(ev)
            mujoco.mj_step(m_bare, d_bare)
            plug.on_post_step(ev)

        # 5. Defensive fail-closed guard if assembly ctrl is called on a bare model.
        plug.play_mode = "physics_unwelded_sapling_planting_neural"
        u_safe = plug._compute_assembly_qp_ctrl(m_bare, d_bare, 0.01)
        self.assertEqual(plug._asm_status, "scene_missing")
        self.assertTrue(np.allclose(u_safe, plug.tonic_level))


if __name__ == "__main__":
    unittest.main()
