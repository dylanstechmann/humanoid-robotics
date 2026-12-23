"""Milestone 33 verification tests: Track A sapling_planting infrastructure upgrades
(opt-in stage1_squeeze_n / stage1_lift_height_m / stage1_reactive_grasp and
stage2_high_clearance deeper bilateral tamp targets in sapling_planting_qp.py,
Stage-1 clean-seating buffer filtering and best-of-mode teacher collection in
distill_assembly_policy.py, Stage-1 force-margin ES reward shaping and
--enc-obs-cols task-extra column slicing in finetune_recurrent_es.py),
forward-compatible hierarchical policy schema recognition in test_anthro_m23.py,
honest fail-closed hold-back of sapling_planting at 8/9 (88.9%) zero-QP recurrent
promotion with zero demotions, 30 MuJoCo Studio presets, and 15-clip <= 250 KiB
showcase bundle integrity.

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
import math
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
from tools.anthro import promote_recurrent_policy as prp  # noqa: E402

_MISSING = object()

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

M33_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "finetune_recurrent_es.py",
    REPO_ROOT / "tests" / "test_anthro_m23.py",
    REPO_ROOT / "tests" / "test_anthro_m33.py",
    REPO_ROOT / ".github" / "workflows" / "ci.yml",
    REPO_ROOT / "README.md",
    REPO_ROOT / "rl" / "README.md",
    REPO_ROOT / "docs" / "anthro-01-model-audit.md",
    REPO_ROOT / "docs" / "rl-task-suite-roadmap.md",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "README.md",
    REPO_ROOT / "tools" / "anthro" / "studio" / "README.md",
)

ALL_PROMOTED_RECURRENT_POLICIES: tuple[str, ...] = (
    "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json",
    "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json",
    "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json",
)


def _restore_sys_modules(saved: dict[str, Any]) -> None:
    for key, val in saved.items():
        if val is _MISSING:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = val


def _load_isolated_module(mod_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_studio_messages_stdlib() -> Any:
    """Import ``tools/anthro/studio/messages.py`` in pure stdlib with isolated stubs."""
    keys = (
        "mujoco",
        "mujoco.studio",
        "mujoco.studio.messages",
    )
    need_stub = (
        importlib.util.find_spec("mujoco") is None
        or importlib.util.find_spec("mujoco.studio") is None
    )
    saved: dict[str, Any] = {}
    attached_studio = False
    mj_parent: Any = None
    if need_stub:
        saved = {k: sys.modules.get(k, _MISSING) for k in keys}
        existing_mj = sys.modules.get("mujoco")
        m_mj = existing_mj if existing_mj is not None else types.ModuleType("mujoco")
        m_st = types.ModuleType("mujoco.studio")
        m_msg = types.ModuleType("mujoco.studio.messages")

        class _Base:
            pass

        m_msg.Event = _Base
        m_msg.Snapshot = _Base
        m_st.messages = m_msg
        if existing_mj is not None and not hasattr(existing_mj, "studio"):
            attached_studio = True
            mj_parent = existing_mj
        m_mj.studio = m_st
        sys.modules["mujoco"] = m_mj
        sys.modules["mujoco.studio"] = m_st
        sys.modules["mujoco.studio.messages"] = m_msg
    try:
        return _load_isolated_module(
            "_anthro_m33_studio_messages",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
        )
    finally:
        sys.modules.pop("_anthro_m33_studio_messages", None)
        if attached_studio and mj_parent is not None and hasattr(mj_parent, "studio"):
            delattr(mj_parent, "studio")
        if saved:
            _restore_sys_modules(saved)


class AnthroM33StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 33 tests: hygiene, Track A contracts, honest hold-back & zero demotions."""

    def test_m33_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M33_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M33 file: {path}")
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".json", ".yml"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m33_track_a_api_and_m23_hierarchical_contracts(self) -> None:
        spp_src = (REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py").read_text(
            encoding="ascii"
        )
        for token in (
            "stage1_squeeze_n: float | None = None",
            "stage1_lift_height_m: float | None = None",
            "stage1_reactive_grasp: bool = True",
            "self.stage1.SQUEEZE_HOLD_N = float(self.stage1_squeeze_n)",
            "hover_dz = 0.060 if self.stage2_high_clearance else 0.075",
            "z_tamp_r = -0.018",
            "z_tamp_l = -0.020",
        ):
            self.assertIn(token, spp_src, f"Missing sapling_planting_qp token {token!r}")

        asm_src = (REPO_ROOT / "rl" / "distill_assembly_policy.py").read_text(encoding="ascii")
        for token in (
            "def _sapling_stage1_clean_seated(",
            "--filter-s1-success",
            "--best-of-teacher-s1",
            "--stage1-lift-height-m",
            "--stage1-squeeze-n",
            "--no-stage1-reactive-grasp",
            "s1_man_kept",
            '"stage1_only": True',
        ):
            self.assertIn(token, asm_src, f"Missing distill_assembly_policy token {token!r}")

        es_src = (REPO_ROOT / "rl" / "finetune_recurrent_es.py").read_text(encoding="ascii")
        for token in (
            "enc_obs_start: int | None = None",
            "def _resolve_enc_obs_slice(",
            "--enc-obs-cols",
            "enc_obs_cols: int = 0",
            "r_pass = 2.5 if passed else 0.0",
            "if peak_rb_n > 72.0:",
            "r_pen -= 0.08 * (peak_rb_n - 72.0)",
        ):
            self.assertIn(token, es_src, f"Missing finetune_recurrent_es token {token!r}")

        m23_src = (REPO_ROOT / "tests" / "test_anthro_m23.py").read_text(encoding="ascii")
        self.assertIn("humanoid-robotics/anthro-hierarchical-recurrent-policy/1", m23_src)
        self.assertIn("verify_hierarchical_recurrent_parity_fixture_stdlib", m23_src)

    def test_m33_honest_fail_closed_holdback_zero_demotions_and_15clip_showcase(self) -> None:
        from tools.anthro import export_showcase_clips as esc

        # Honest fail-closed hold-back: sapling_planting was NOT promoted without passing gates.
        held_pol = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "assembly"
            / "trained_sapling_planting_gru_colab.json"
        )
        held_fix = held_pol.with_name(f"{held_pol.stem}_parity_fixture.json")
        self.assertFalse(held_pol.exists(), "Unpromoted sapling policy must not be committed")
        self.assertFalse(held_fix.exists(), "Unpromoted sapling parity fixture must not exist")

        # Studio stays cleanly at 30 presets / 8 neural task modes (no unpromoted Preset #31).
        msg = _load_studio_messages_stdlib()
        self.assertEqual(len(msg.WORKBENCH_PRESETS), 30)
        self.assertNotIn("unwelded_sapling_planting_neural", msg.WORKBENCH_PRESETS)
        self.assertNotIn("physics_unwelded_sapling_planting_neural", msg.PLAY_MODES)

        ntc_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py"
        ).read_text(encoding="ascii")
        self.assertNotIn('"sapling_planting"', ntc_src)
        self.assertNotIn("trained_sapling_planting_gru_colab.json", ntc_src)

        # Zero demotions: all 8/9 (88.9%) promoted zero-QP recurrent policies + fixtures pass
        # hygiene and stdlib float32 parity (< 1e-5).
        self.assertEqual(len(ALL_PROMOTED_RECURRENT_POLICIES), 8)
        for rel in ALL_PROMOTED_RECURRENT_POLICIES:
            pol_path = REPO_ROOT / rel
            fix_path = pol_path.with_name(f"{pol_path.stem}_parity_fixture.json")
            self.assertTrue(pol_path.exists(), f"Promoted policy missing: {rel}")
            self.assertTrue(fix_path.exists(), f"Parity fixture missing: {fix_path.name}")
            raw_pol = pol_path.read_text(encoding="utf-8")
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
            if ra.is_hierarchical_recurrent_policy(pol):
                err = ra.verify_hierarchical_recurrent_parity_fixture_stdlib(pol, fix)
            else:
                err = ra.verify_recurrent_parity_fixture_stdlib(pol, fix)
            self.assertLess(err, 1.0e-5, f"Stdlib parity drift on {pol_path.name}: {err}")

        # 15-clip <= 250 KiB showcase bundle remains intact (sapling_planting_tamp preserved).
        self.assertNotIn("sapling_planting_gru", esc.REQUIRED_CLIP_IDS)
        self.assertIn("sapling_planting_tamp", esc.REQUIRED_CLIP_IDS)
        sc_path = esc.DEFAULT_SHOWCASE_PATH
        sc_bytes = sc_path.read_bytes()
        sc_text = sc_bytes.decode("ascii")
        sc_bundle = json.loads(sc_text)
        summary = esc.validate_showcase_clips_bundle(
            sc_bundle, raw_bytes=len(sc_bytes), raw_text=sc_text
        )
        self.assertTrue(summary["valid"])
        self.assertEqual(int(summary["clip_count"]), 15)
        self.assertLessEqual(int(summary["size_bytes"]), esc.MAX_BUNDLE_BYTES)
        self.assertIn("sapling_planting_tamp", summary["clips"])
        self.assertTrue(summary["clips"]["sapling_planting_tamp"]["passed"])


def _qr_orthonormal(rows: int, cols: int, seed: int) -> Any:
    import numpy as np

    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((rows, cols)))
    return q[:, :cols].astype(np.float32)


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


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("numpy") is not None,
    "MuJoCo 4.1.0 and NumPy required for M33 physics tests",
)
class AnthroM33MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 verification of M33 Track A sapling, distiller, and ES upgrades."""

    def test_sapling_track_a_parameter_validation_and_default_invariance(self) -> None:
        import mujoco
        import numpy as np

        from tools.anthro import (
            env_covering_suite as ecs,
            sapling_planting_qp as spp,
            workbench_reach_qp as wqp,
        )

        spec, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=1.0, covering="elastomer_rubber", lod="lod2"
        )
        m = _compile_retry(spec)
        ecs.apply_non_bio_covering_and_gravity(m, covering="elastomer_rubber", gravity_g=1.0)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        topo = wqp.build_coupling_topology()

        for bad_val in (0.0, -5.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                spp.UnweldedSaplingPlantingController(
                    m, topo, data_ref=d, stage1_squeeze_n=bad_val
                )
            with self.assertRaises(ValueError):
                spp.UnweldedSaplingPlantingController(
                    m, topo, data_ref=d, stage1_lift_height_m=bad_val
                )

        c_def = spp.UnweldedSaplingPlantingController(
            m, topo, data_ref=d, covering="elastomer_rubber", gravity_g=1.0
        )
        self.assertIsNone(c_def.stage1_squeeze_n)
        self.assertIsNone(c_def.stage1_lift_height_m)
        self.assertTrue(c_def.stage1_reactive_grasp)
        self.assertFalse(c_def.stage2_high_clearance)

        c_opt = spp.UnweldedSaplingPlantingController(
            m,
            topo,
            data_ref=d,
            covering="elastomer_rubber",
            gravity_g=1.0,
            stage2_high_clearance=True,
            stage1_squeeze_n=15.0,
            stage1_lift_height_m=0.18,
            stage1_reactive_grasp=False,
        )
        self.assertEqual(c_opt.stage1_squeeze_n, 15.0)
        self.assertEqual(c_opt.stage1.SQUEEZE_N, 15.0)
        self.assertEqual(c_opt.stage1.SQUEEZE_HOLD_N, 15.0)
        self.assertEqual(c_opt.stage1_lift_height_m, 0.18)
        self.assertAlmostEqual(
            float(c_opt.stage1.w_li[2] - c_opt.stage1.w_pi[2]),
            0.072 * (0.18 / 0.08),
            places=6,
        )
        self.assertNotAlmostEqual(
            float(c_opt.stage1.w_li[2]), float(c_def.stage1.w_li[2]), places=3
        )
        self.assertFalse(c_opt.stage1_reactive_grasp)
        self.assertFalse(bool(c_opt.stage1.reactive_grasp))
        self.assertTrue(c_opt.stage2_high_clearance)
        # Opt-in stage2_high_clearance updates both lift-clear and deeper bilateral tamp keyframes.
        self.assertGreater(
            float(np.max(np.abs(c_opt._s2_q["s2_lift_clear"] - c_def._s2_q["s2_lift_clear"]))),
            0.05,
        )
        self.assertGreater(
            float(
                np.max(
                    np.abs(
                        c_opt._s2_q["s2_gentle_soil_tamp"]
                        - c_def._s2_q["s2_gentle_soil_tamp"]
                    )
                )
            ),
            1.0e-3,
        )

    def test_sapling_stage2_high_clearance_nominal_bilateral_tamp(self) -> None:
        import mujoco
        import numpy as np

        from tools.anthro import (
            env_covering_suite as ecs,
            safety_harness_rig as shr,
            sapling_planting_qp as spp,
            workbench_reach_qp as wqp,
        )

        trial = spp.default_sapling_planting_suite_trials()[0]
        spec, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=trial.gravity_g,
            covering=trial.covering,
            sapling_mass_scale=trial.sapling_mass_scale,
            sapling_dx_m=trial.sapling_dx_m,
            sapling_dy_m=trial.sapling_dy_m,
            lod="lod2",
        )
        m = _compile_retry(spec)
        ecs.apply_non_bio_covering_and_gravity(
            m, covering=trial.covering, gravity_g=trial.gravity_g
        )
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        mon = shr.SafetyRigMonitor(
            m,
            shr.SafetyHarnessConfig(
                enable_tether=True,
                tether_slack_m=0.30,
                court_protection=True,
                court_covering=trial.covering,
                gravity_g=trial.gravity_g,
            ),
        )
        mon.reset()
        ctrl = spp.UnweldedSaplingPlantingController(
            m,
            wqp.build_coupling_topology(),
            data_ref=d,
            covering=trial.covering,
            gravity_g=trial.gravity_g,
            stage2_high_clearance=True,
        )
        ctrl.reset(0.05, 0.0)

        rb_bid = int(m.body(spp.SAPLING_BODY_NAME).id)
        rb_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, spp.ROOTBALL_GEOM_NAME))
        tamp_l_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, spp.TAMP_PAD_L_GEOM))
        tamp_r_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, spp.TAMP_PAD_R_GEOM))
        cav_sid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, spp.PLANTER_CAVITY_SITE))
        hand_bids = frozenset(
            int(m.body(nm).id)
            for nm in (list(wqp.HAND_COLLISION_BODIES_L) + list(wqp.HAND_COLLISION_BODIES_R))
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm) >= 0
        )
        dt_ctrl = float(m.opt.timestep) * 5
        fbuf = np.zeros(6, dtype=np.float64)
        tamp_l_cnt = 0
        tamp_r_cnt = 0
        peak_tamp_n = 0.0
        peak_rb_n = 0.0
        for k in range(int(ctrl.total_steps) + 30):
            act, _ = ctrl.compute_ctrl(m, d, ctrl_step=k, dt_ctrl=dt_ctrl)
            d.ctrl[: wqp.ANTHRO_NU] = act
            for _ in range(5):
                mujoco.mj_step(m, d)
                mon.sample_substep(m, d)
                for cid in range(int(d.ncon)):
                    con = d.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                    if (g1 == rb_gid and b2 in hand_bids) or (
                        g2 == rb_gid and b1 in hand_bids
                    ):
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(m, d, cid, fbuf)
                        peak_rb_n = max(peak_rb_n, abs(float(fbuf[0])))
                    if (g1 == tamp_l_gid and b2 in hand_bids) or (
                        g2 == tamp_l_gid and b1 in hand_bids
                    ):
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(m, d, cid, fbuf)
                        fn = abs(float(fbuf[0]))
                        if fn > 0.25:
                            tamp_l_cnt += 1
                            peak_tamp_n = max(peak_tamp_n, fn)
                    if (g1 == tamp_r_gid and b2 in hand_bids) or (
                        g2 == tamp_r_gid and b1 in hand_bids
                    ):
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(m, d, cid, fbuf)
                        fn = abs(float(fbuf[0]))
                        if fn > 0.25:
                            tamp_r_cnt += 1
                            peak_tamp_n = max(peak_tamp_n, fn)

        cav = d.site_xpos[cav_sid]
        rb = d.xpos[rb_bid]
        xy_err_mm = float(np.linalg.norm(rb[:2] - cav[:2]) * 1000.0)
        up_cos = float(d.xmat[rb_bid].reshape(3, 3)[2, 2])
        rig = mon.summary()
        self.assertLessEqual(xy_err_mm, 36.0)
        self.assertGreaterEqual(up_cos, 0.96)
        self.assertGreater(tamp_l_cnt, 0)
        self.assertGreater(tamp_r_cnt, 0)
        self.assertLessEqual(peak_tamp_n, 80.0)
        self.assertLessEqual(peak_rb_n, 85.0)
        self.assertLessEqual(float(rig["tether_peak_tension_n"]), 1.0e-6)
        self.assertEqual(int(rig["non_rubber_floor_contacts"]), 0)

    def test_distill_assembly_stage1_clean_seated_and_validation(self) -> None:
        from rl import distill_assembly_policy as dap

        clean = {
            "nan_free": True,
            "max_lift_mm": 125.0,
            "xy_err_mm": 14.5,
            "z_err_mm": 4.2,
            "upright_cos": 0.995,
            "peak_rb_n": 58.0,
            "peak_tether_tension_n": 0.0,
            "non_rubber_floor_contacts": 0,
        }
        self.assertTrue(dap._sapling_stage1_clean_seated(clean))

        negatives = (
            {"nan_free": False},
            {"max_lift_mm": 49.9},
            {"xy_err_mm": 36.1},
            {"z_err_mm": 18.1},
            {"upright_cos": 0.959},
            {"peak_rb_n": 85.1},
            {"peak_tether_tension_n": 1.1},
            {"non_rubber_floor_contacts": 1},
        )
        for patch in negatives:
            bad = dict(clean)
            bad.update(patch)
            self.assertFalse(
                dap._sapling_stage1_clean_seated(bad),
                f"Expected False for boundary violation {patch!r}",
            )

        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="sapling_planting", hierarchical=False, filter_s1_success=True
            )
        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="modular_plastic_assembly",
                arch="decoupled_gru",
                hierarchical=True,
                best_of_teacher_s1=True,
            )
        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="modular_plastic_assembly", stage1_lift_height_m=0.18
            )
        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="sapling_planting", stage1_lift_height_m=0.0
            )
        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="modular_plastic_assembly", stage1_squeeze_n=15.0
            )
        with self.assertRaises(ValueError):
            dap.distill_assembly_policy(
                task="sapling_planting", stage1_squeeze_n=-1.0
            )

    def test_finetune_es_enc_obs_cols_slice_and_in_place_fold_parity(self) -> None:
        import numpy as np

        from rl import finetune_recurrent_es as fes

        with self.assertRaises(ValueError):
            fes.compute_es_param_layout(
                rank=24, hidden_dim=224, enc_dim=224, extra_obs_dim=6, enc_obs_start=-1
            )
        with self.assertRaises(ValueError):
            fes._resolve_enc_obs_slice(
                1531, {"extra_obs_dim": 20, "enc_obs_start": 1515}
            )
        with self.assertRaises(ValueError):
            fes.finetune_recurrent_es(
                task="sapling_planting",
                base_policy_path=REPO_ROOT
                / "robots"
                / "anthro-01"
                / "policies"
                / "domestic"
                / "trained_fruit_juicing_gru_colab.json",
                out_path=REPO_ROOT / "rl" / "runs" / "_unused_m33_test.json",
                enc_obs_cols=-1,
            )

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_fruit_juicing_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))
        u_man = _qr_orthonormal(126, 24, 3301)
        u_bal = _qr_orthonormal(290, 24, 3302)
        v_h = _qr_orthonormal(224, 12, 3303)
        v_enc = _qr_orthonormal(224, 12, 3304)
        v_hb = _qr_orthonormal(224, 12, 3305)
        v_enc_b = _qr_orthonormal(224, 12, 3306)

        # Restrict task-extra encoder adaptation strictly to columns [1515:1521] (6 cols).
        layout = fes.compute_es_param_layout(
            rank=24,
            hidden_dim=224,
            enc_dim=224,
            extra_obs_dim=6,
            enc_obs_start=1515,
            hidden_rank=12,
            enc_rank=12,
            adapt_balance=True,
            bal_rank=24,
            bal_hidden_dim=224,
            bal_enc_dim=224,
            bal_hidden_rank=12,
            bal_enc_rank=12,
            adapt_bal_extra_enc=True,
        )
        self.assertEqual(int(layout["enc_obs_start"]), 1515)
        self.assertEqual(int(layout["n_enc"]), 12 * 6)
        self.assertEqual(int(layout["n_bal_enc"]), 12 * 6)
        self.assertEqual(fes._resolve_enc_obs_slice(1531, layout), (1515, 1521))

        theta = np.random.default_rng(33).normal(0.0, 0.004, size=(layout["total_dim"],)).astype(
            np.float32
        )
        folded = fes.fold_manip_es_delta_into_policy(
            pol,
            theta,
            u_man,
            layout,
            v_h=v_h,
            v_enc=v_enc,
            u_bal_torque=u_bal,
            v_hb=v_hb,
            v_enc_b=v_enc_b,
            target_skill="stage2",
            policy_quality="m33_unit_test_enc_obs_cols",
        )
        self.assertEqual(folded["skills"]["stage1"], pol["skills"]["stage1"])
        par = ra.verify_hierarchical_recurrent_policy_parity(folded, seq_steps=16, seed=33)
        self.assertTrue(par["passed"])
        self.assertLess(float(par["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

        # Confirm ONLY columns [1515:1521] changed on stage2 enc_w (both manip & balance).
        c_base = ra.compile_any_policy_numpy(pol)
        c_folded = ra.compile_any_policy_numpy(folded)
        for br in ("manip", "balance"):
            base_ew = c_base.stage2._br[br]["enc_w"]
            fold_ew = c_folded.stage2._br[br]["enc_w"]
            self.assertEqual(float(np.max(np.abs(fold_ew[:, :1515] - base_ew[:, :1515]))), 0.0)
            self.assertEqual(float(np.max(np.abs(fold_ew[:, 1521:] - base_ew[:, 1521:]))), 0.0)
            self.assertGreater(
                float(np.max(np.abs(fold_ew[:, 1515:1521] - base_ew[:, 1515:1521]))), 1.0e-6
            )

        # Confirm _apply_theta_to_compiled matches fold_manip_es_delta_into_policy (< 1e-6).
        c_inplace = ra.compile_any_policy_numpy(pol)
        s2_man = c_inplace.stage2._br["manip"]
        s2_bal = c_inplace.stage2._br["balance"]
        fes._apply_theta_to_compiled(
            c_inplace.stage2,
            s2_man["head_w"].copy(),
            s2_man["head_b"].copy(),
            s2_man["enc_w"].copy(),
            theta,
            u_man,
            layout,
            v_h=v_h,
            v_enc=v_enc,
            base_bal_hw=s2_bal["head_w"].copy(),
            base_bal_hb=s2_bal["head_b"].copy(),
            base_bal_enc_w=s2_bal["enc_w"].copy(),
            u_bal_torque=u_bal,
            v_hb=v_hb,
            v_enc_b=v_enc_b,
        )
        c_folded.reset()
        c_inplace.reset()
        c_folded.step_idx = 1066
        c_inplace.step_idx = 1066
        obs_rng = np.random.default_rng(330)
        for _ in range(10):
            obs = obs_rng.normal(0.0, 0.4, size=(1531,)).astype(np.float32)
            diff = float(np.max(np.abs(c_folded.step(obs) - c_inplace.step(obs))))
            self.assertLess(diff, 1.0e-6)


if __name__ == "__main__":
    unittest.main()
