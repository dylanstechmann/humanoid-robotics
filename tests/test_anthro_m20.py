"""Milestone 20 modular unit & integration tests (Tracks A, B, C, D, E).

Stdlib tests execute under ``PYTHONPATH=src python3 -B -m unittest discover -s tests``
with zero third-party dependencies. MuJoCo 4.1.0 / Gymnasium / Studio / MJWarp tests
run automatically whenever those optional dependencies are installed.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.export_policy import (  # noqa: E402
    ACTION_DIM,
    OBS_DIM,
    PARITY_FIXTURE_SCHEMA,
    POLICY_SCHEMA,
    compute_file_sha256,
    infer_policy_stdlib,
    validate_policy_dict,
)

try:
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    HAS_MUJOCO = True
except ImportError:
    mujoco = None
    np = None
    HAS_MUJOCO = False

try:
    import gymnasium  # type: ignore[import-not-found]

    HAS_GYMNASIUM = True
except ImportError:
    gymnasium = None
    HAS_GYMNASIUM = False

try:
    from mujoco.studio import messages as studio_messages  # type: ignore[import-not-found]
    from mujoco.studio import sim as studio_sim  # type: ignore[import-not-found]
    from mujoco.studio import sim_history as studio_sim_history  # type: ignore[import-not-found]
    from mujoco.studio import ux as studio_ux  # type: ignore[import-not-found]
    from mujoco.studio.app import plugins as studio_app_plugins  # type: ignore[import-not-found]

    HAS_STUDIO = True
except ImportError:
    studio_messages = None
    studio_sim = None
    studio_sim_history = None
    studio_ux = None
    studio_app_plugins = None
    HAS_STUDIO = False

try:
    import mujoco_warp  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    import warp  # type: ignore[import-not-found]

    HAS_MJWARP_TORCH = True
except ImportError:
    mujoco_warp = None
    torch = None
    warp = None
    HAS_MJWARP_TORCH = False

POLICIES_DIR = REPO_ROOT / "robots" / "anthro-01" / "policies"
PHYSICS_XML_PATH = (
    REPO_ROOT / "robots" / "anthro-01" / "model" / "anthro01_physics.xml"
)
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


def _extract_argparse_flags(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if arg.value.startswith("--"):
                        flags.add(arg.value)
    return flags


class AnthroM20StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 20 hygiene, schema, CLI sync, and policy parity tests."""

    def test_m20_files_pure_ascii_and_zero_host_paths(self) -> None:
        m20_files = [
            REPO_ROOT / "tools" / "anthro" / "stand_balance_qp.py",
            REPO_ROOT / "tools" / "anthro" / "bipedal_step_qp.py",
            REPO_ROOT / "tools" / "anthro" / "workbench_reach_qp.py",
            REPO_ROOT / "tools" / "anthro" / "unwelded_manipulation_qp.py",
            REPO_ROOT / "tools" / "anthro" / "loco_manipulation_qp.py",
            REPO_ROOT / "tools" / "anthro" / "env_covering_suite.py",
            REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
            REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
            REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
            REPO_ROOT / "rl" / "anthro_env.py",
            REPO_ROOT / "rl" / "batch_rollout.py",
            REPO_ROOT / "rl" / "train_ppo.py",
            REPO_ROOT / "rl" / "train_rtx3080.ps1",
            REPO_ROOT / "rl" / "distill_qp_policy.py",
            REPO_ROOT / "rl" / "mjwarp_vec_env.py",
            REPO_ROOT / "rl" / "train_mjwarp_ppo.py",
            REPO_ROOT / "docs" / "rl-task-suite-roadmap.md",
            Path(__file__).resolve(),
        ]
        for path in m20_files:
            self.assertTrue(path.is_file(), f"Missing M20 file: {path.name}")
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII content in {path.name}")
            match = FORBIDDEN_PATH_RE.search(raw)
            self.assertIsNone(match, f"Forbidden host path in {path.name}: {match}")

    def test_warm_start_cli_flags_synced_between_train_ppo_and_ps1(self) -> None:
        train_flags = _extract_argparse_flags(REPO_ROOT / "rl" / "train_ppo.py")
        ps1_text = (REPO_ROOT / "rl" / "train_rtx3080.ps1").read_text(encoding="utf-8")
        ps_flags = set(re.findall(r'\$TrainPayload\.Add\("(--[a-z0-9-]+)"\)', ps1_text))
        for flag in ("--init-from-policy", "--init-log-std"):
            self.assertIn(flag, train_flags)
            self.assertIn(flag, ps_flags)
        for token in (
            "[string]$InitPolicy",
            "[double]$InitLogStd",
            "-InitPolicy and -ResumeModel are mutually exclusive",
        ):
            self.assertIn(token, ps1_text)

    def test_all_checked_in_policies_and_parity_fixtures(self) -> None:
        xml_sha = compute_file_sha256(PHYSICS_XML_PATH)
        policy_files = sorted(
            p
            for p in POLICIES_DIR.glob("*.json")
            if not p.name.endswith("_parity_fixture.json")
        )
        self.assertGreaterEqual(len(policy_files), 1)
        self.assertIn("smoke_untrained.json", [p.name for p in policy_files])

        from rl import recurrent_actor as ra

        for p_file in policy_files:
            raw = p_file.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Policy {p_file.name} must be pure ASCII")
            self.assertIsNone(FORBIDDEN_PATH_RE.search(raw))
            pol = json.loads(raw)
            fixture_path = POLICIES_DIR / f"{p_file.stem}_parity_fixture.json"
            self.assertTrue(
                fixture_path.is_file(),
                f"Missing paired parity fixture for {p_file.name}",
            )
            fix_raw = fixture_path.read_text(encoding="utf-8")
            self.assertTrue(fix_raw.isascii())
            fix = json.loads(fix_raw)
            if ra.is_recurrent_policy(pol):
                ra.validate_recurrent_policy_dict(pol)
                self.assertEqual(pol["schema"], ra.RECURRENT_POLICY_SCHEMA)
                self.assertEqual(pol["obs_dim"], OBS_DIM)
                self.assertEqual(pol["action_dim"], ACTION_DIM)
                self.assertEqual(pol["physics_xml_sha256"], xml_sha)
                self.assertIn("simulation", pol["disclaimer"].lower())
                self.assertEqual(fix["schema"], ra.RECURRENT_PARITY_FIXTURE_SCHEMA)
                self.assertTrue(fix["passed"])
                max_err = ra.verify_recurrent_parity_fixture_stdlib(pol, fix)
                self.assertLess(
                    max_err, 1e-5, f"Recurrent parity drift on {p_file.name}: {max_err:.3e}"
                )
            else:
                validate_policy_dict(pol)
                self.assertEqual(pol["schema"], POLICY_SCHEMA)
                self.assertEqual(pol["obs_dim"], OBS_DIM)
                self.assertEqual(pol["action_dim"], ACTION_DIM)
                self.assertEqual(pol["physics_xml_sha256"], xml_sha)
                self.assertIn("simulation", pol["disclaimer"].lower())
                self.assertEqual(fix["schema"], PARITY_FIXTURE_SCHEMA)
                self.assertEqual(fix["policy_file"], p_file.name)
                self.assertEqual(fix["physics_xml_sha256"], xml_sha)
                self.assertEqual(len(fix["cases"]), 3)
                max_err = 0.0
                for case in fix["cases"]:
                    out = infer_policy_stdlib(pol, case["obs"])
                    self.assertEqual(len(out), ACTION_DIM)
                    for a, b in zip(out, case["expected_action"], strict=True):
                        self.assertTrue(math.isfinite(a) and 0.0 <= a <= 1.0)
                        max_err = max(max_err, abs(a - float(b)))
                self.assertLess(max_err, 1e-5, f"Parity drift on {p_file.name}: {max_err:.3e}")

    def test_roadmap_removes_wood_and_defers_bioprinted_skin(self) -> None:
        doc = (REPO_ROOT / "docs" / "rl-task-suite-roadmap.md").read_text(
            encoding="utf-8"
        )
        for token in (
            "simulation_only: true",
            "physical_operation_authorized: false",
            "manufacturing_release: false",
            "BG-001..015",
            "soccer_goalie",
            "tennis_rally",
            "SafetyHarnessRig",
            "fruit_juicing",
            "pancake_cooking",
            "laundry_handling",
            "modular_plastic_assembly",
            "bioprinted_skin",
            "elastomer_rubber",
        ):
            self.assertIn(token, doc)


@unittest.skipUnless(HAS_MUJOCO, "mujoco and numpy are required")
class AnthroM20MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 integration tests for M20 Tracks A, B, C, and E."""

    def test_track_a_yaw_turn_goal_arrival_fail_closed_and_2cpu_determinism(self) -> None:
        from tools.anthro import bipedal_step_qp as bsq

        r_turn = bsq.run_locomotion_v2_harness(
            num_steps=6,
            stride_scale=0.68,
            recover_steps=200,
            target_yaw_deg=-25.0,
            trial_name="m20_test_turn_r25",
        )
        self.assertTrue(r_turn["passed"], r_turn["failure_reasons"])
        self.assertLessEqual(r_turn["summary"]["yaw_error_deg"], 5.0)
        self.assertGreaterEqual(r_turn["summary"]["end_stance_width_mm"], 120.0)

        r_goal = bsq.run_locomotion_v2_harness(
            num_steps=4,
            stride_scale=0.75,
            recover_steps=200,
            goal_xy_m=(0.0, -0.325),
            trial_name="m20_test_goal_arrival",
        )
        self.assertTrue(r_goal["passed"], r_goal["failure_reasons"])
        self.assertLessEqual(r_goal["summary"]["goal_xy_error_mm"], 25.0)

        r_fail = bsq.run_locomotion_v2_harness(
            num_steps=4,
            stride_scale=0.75,
            recover_steps=200,
            mode="tonic_baseline",
            trial_name="m20_test_fail_tonic",
        )
        self.assertFalse(r_fail["passed"])
        self.assertTrue(r_fail["nan_free"])
        self.assertIsNotNone(r_fail["failure_reason"])

        # 2-CPU OPENBLAS_CORETYPE bit-for-bit determinism check on Track A stepping.
        digests: list[str] = []
        code = (
            "import json; from tools.anthro import bipedal_step_qp as bsq; "
            "rep = bsq.run_locomotion_v2_harness(num_steps=2, stride_scale=0.75, recover_steps=50, target_yaw_deg=-15.0); "
            "print(json.dumps(rep, sort_keys=True, ensure_ascii=True))"
        )
        for coretype in ("Haswell", "SkylakeX"):
            env = dict(os.environ)
            env["OPENBLAS_CORETYPE"] = coretype
            env["OPENBLAS_NUM_THREADS"] = "1"
            out = subprocess.check_output(
                [sys.executable, "-B", "-c", code],
                cwd=str(REPO_ROOT),
                env=env,
                text=True,
            )
            digests.append(hashlib.sha256(out.encode("utf-8")).hexdigest())
        self.assertEqual(digests[0], digests[1], "Track A OPENBLAS_CORETYPE drift detected")

    def test_track_b_zero_reset_walk_to_workbench_both_tasks_and_fail_closed(self) -> None:
        from tools.anthro import loco_manipulation_qp as lmq

        for task_name in ("tabletop", "vial_to_tote"):
            rep = lmq.run_unwelded_loco_manip_harness(
                task=task_name,
                trial_name=f"m20_test_lm_{task_name}",
            )
            self.assertTrue(rep["passed"], f"{task_name}: {rep['failure_reasons']}")
            self.assertTrue(rep["scene"]["zero_simulation_reset_between_stages"])
            self.assertTrue(rep["simulation_only"])
            self.assertFalse(rep["physical_operation_authorized"])
            self.assertEqual(rep["summary"]["stage2_hand_table_penetrations"], 0)
            self.assertGreaterEqual(rep["summary"]["lift_grasp_retention"], 0.85)
            self.assertGreaterEqual(rep["summary"]["transport_grasp_retention"], 0.85)
            if task_name == "vial_to_tote":
                self.assertTrue(rep["summary"]["inside_cavity"])

        rep_fail = lmq.run_unwelded_loco_manip_harness(
            task="tabletop",
            stage2_phase_steps={"pinch_close": 10},
            trial_name="m20_test_lm_fail_grasp",
        )
        self.assertFalse(rep_fail["passed"])
        self.assertTrue(rep_fail["nan_free"])
        self.assertIsNotNone(rep_fail["failure_reason"])

    def test_track_e_non_bio_coverings_gravity_and_bioprinted_skin_deferral(self) -> None:
        from tools.anthro import compose_anthro_scene, env_covering_suite as ecs

        m_test = compose_anthro_scene.build_anthro_visual_spec(
            lod="lod1",
            covering="none",
            include_workbench=False,
            include_tote=False,
            include_prop=False,
            dynamic_props=False,
            pelvis_weld_stand=False,
        ).compile()
        with self.assertRaises(ValueError):
            ecs.apply_non_bio_covering_and_gravity(
                m_test, covering="bioprinted_skin", gravity_g=1.0
            )
        meta = ecs.apply_non_bio_covering_and_gravity(
            m_test, covering="elastomer_rubber", gravity_g=0.165
        )
        self.assertTrue(meta["hands_unobscured"])
        self.assertEqual(meta["sole_priority"], 1)
        self.assertAlmostEqual(meta["gravity_g"], 0.165, places=4)
        self.assertGreater(meta["foot_collision_geoms_updated"], 0)

        for cov, grav in (
            ("printed_metal", 0.378),
            ("elastomer_rubber", 0.165),
        ):
            r_bal = ecs.run_env_covering_balance_trial(
                covering=cov, gravity_g=grav, duration_s=3.0
            )
            self.assertTrue(r_bal["passed"], f"{cov}@{grav}: {r_bal['failure_reasons']}")

        r_moon_step = ecs.run_env_covering_step_trial(
            covering="elastomer_rubber",
            gravity_g=0.165,
            num_steps=4,
            stride_scale=0.60,
            recover_steps=200,
        )
        self.assertTrue(r_moon_step["passed"], r_moon_step["failure_reasons"])

        r_ice = ecs.run_env_covering_balance_trial(
            covering="none",
            gravity_g=0.165,
            duration_s=3.5,
            push_force_n=(35.0, 0.0, 0.0),
            push_start_s=1.2,
            push_duration_s=0.25,
            sole_friction_override=0.05,
        )
        self.assertFalse(r_ice["passed"])
        self.assertTrue(r_ice["nan_free"])
        self.assertIsNotNone(r_ice["failure_reason"])

    def test_track_c_cpu_distillation_smoke_and_batch_rollout_covering(self) -> None:
        from rl.batch_rollout import evaluate_policy_batch
        from rl.distill_qp_policy import run_dagger_distillation

        with tempfile.TemporaryDirectory() as tmpdir:
            out_pol = Path(tmpdir) / "smoke_distill.json"
            out_fix = Path(tmpdir) / "smoke_distill_parity_fixture.json"
            rep = run_dagger_distillation(
                task="stand_balance",
                rounds=1,
                episodes_per_round=1,
                horizon_steps=25,
                eval_episodes=1,
                eval_steps=20,
                net_arch=[64, 64],
                epochs_per_round=3,
                batch_size=16,
                backend="numpy",
                seed=42,
                out_policy_path=out_pol,
                out_parity_fixture_path=out_fix,
            )
            self.assertTrue(out_pol.is_file())
            self.assertTrue(out_fix.is_file())
            self.assertLess(rep["max_stdlib_vs_numpy_err"], 1e-5)

            br = evaluate_policy_batch(
                out_pol,
                task="stand_balance",
                n_envs=2,
                steps=10,
                nthread=1,
                gravity_g=0.165,
                covering="elastomer_rubber",
            )
            self.assertTrue(br["all_finite"])
            self.assertAlmostEqual(br["gravity_g"], 0.165, places=4)
            self.assertEqual(br["covering"], "elastomer_rubber")

        if HAS_GYMNASIUM:
            from rl.anthro_env import AnthroEnv

            env = AnthroEnv(
                task="stand_balance", gravity_g=0.378, covering="printed_polymer"
            )
            try:
                obs, info = env.reset(seed=42)
                self.assertEqual(obs.shape, (OBS_DIM,))
                self.assertAlmostEqual(info["gravity_g"], 0.378, places=4)
                self.assertEqual(info["covering"], "printed_polymer")
            finally:
                env.close()
            with self.assertRaises(ValueError):
                AnthroEnv(task="stand_balance", covering="bioprinted_skin")

        # If a Colab/trained standing policy is promoted into robots/anthro-01/policies/,
        # verify bounded closed-loop float64 rollout stays upright with zero collapses.
        for candidate_name in (
            "trained_stand_balance_colab.json",
            "distilled_stand_balance.json",
        ):
            cand_path = POLICIES_DIR / candidate_name
            if cand_path.is_file():
                br_cand = evaluate_policy_batch(
                    cand_path,
                    task="stand_balance",
                    n_envs=2,
                    steps=300,
                    nthread=2,
                    seed=42,
                    terminate_on_collapse=True,
                )
                self.assertTrue(br_cand["all_finite"])
                self.assertEqual(
                    br_cand["collapsed_envs"],
                    0,
                    f"Checked-in policy {candidate_name} collapsed in 3.0s eval",
                )
                self.assertGreater(br_cand["mean_com_z"], 0.85)


@unittest.skipUnless(HAS_MUJOCO and HAS_STUDIO, "mujoco and mujoco.studio are required")
class AnthroM20StudioTests(unittest.TestCase):
    """Headless MuJoCo Studio tests for M20 presets, t=0 parity, and SimHistory scrub."""

    def _load_studio_modules(self) -> tuple[object, object, object]:
        studio_dir = REPO_ROOT / "tools" / "anthro" / "studio"
        if str(studio_dir) not in sys.path:
            sys.path.insert(0, str(studio_dir))
        loaded = []
        for mod_name, fname in (
            ("messages", "messages.py"),
            ("anthro_m20_sim_plugin", "sim_plugin.py"),
            ("anthro_m20_viewer_plugin", "viewer_plugin.py"),
        ):
            spec = importlib.util.spec_from_file_location(mod_name, studio_dir / fname)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            loaded.append(mod)
        return loaded[0], loaded[1], loaded[2]

    def test_m20_studio_presets_t0_parity_telemetry_and_sim_history(self) -> None:
        from tools.anthro import (
            bipedal_step_qp as bsq,
            env_covering_suite as ecs,
            loco_manipulation_qp as lmq,
            workbench_reach_qp as wqp,
        )

        msg_mod, sim_mod, viewer_mod = self._load_studio_modules()
        for preset in (
            "unwelded_yaw_turn",
            "unwelded_walk_and_pick",
            "unwelded_lunar_step",
        ):
            self.assertIn(preset, msg_mod.WORKBENCH_PRESETS)
            self.assertIn(preset, msg_mod.WORKBENCH_PRESET_SPECS)

        # smoke_untrained.json must remain index 0 in discover_available_policies.
        discovered = sim_mod.discover_available_policies(REPO_ROOT)
        self.assertEqual(discovered[0], sim_mod.DEFAULT_POLICY_REL)

        class _DummyHandle:
            def __init__(self, m: object, d: object) -> None:
                self.model = m
                self.data = d
                self.sent_snapshots: list[object] = []
                self.reloaded = 0

            def send_to_viewer(self, snap: object) -> None:
                self.sent_snapshots.append(snap)

            def reload(self) -> None:
                self.reloaded += 1

            def set_model(self, spec: object, watch: object = None) -> None:
                del spec, watch

        unpause_ev = studio_messages.StepControlSnapshot(
            pause_state=studio_sim.PauseState.UNPAUSED, speed=100.0
        )

        for preset, mode, n_ctrl in (
            ("unwelded_yaw_turn", "physics_unwelded_yaw_turn_qp", 30),
            ("unwelded_walk_and_pick", "physics_unwelded_loco_manip_qp", 30),
            ("unwelded_lunar_step", "physics_unwelded_lunar_step_qp", 30),
        ):
            plugin_s = sim_mod.AnthroSimPlugin()
            handle_s = _DummyHandle(None, None)
            plugin_s.handle = handle_s
            plugin_s.on_apply_preset(msg_mod.ApplyPresetEvent(preset=preset))
            plugin_s.on_step_control(unpause_ev)
            self.assertEqual(plugin_s.play_mode, mode)
            self.assertFalse(plugin_s.pelvis_weld_stand)

            m_s = plugin_s._build_spec().compile()
            d_s = mujoco.MjData(m_s)
            mujoco.mj_resetDataKeyframe(m_s, d_s, 0)
            mujoco.mj_forward(m_s, d_s)

            # Build standalone reference model + controller for exact t=0 parity check.
            m_ref = plugin_s._build_spec().compile()
            if preset == "unwelded_lunar_step":
                ecs.apply_non_bio_covering_and_gravity(
                    m_ref, covering="elastomer_rubber", gravity_g=0.165
                )
            d_ref = mujoco.MjData(m_ref)
            mujoco.mj_resetDataKeyframe(m_ref, d_ref, 0)
            mujoco.mj_forward(m_ref, d_ref)
            topo = wqp.build_coupling_topology()
            if preset == "unwelded_yaw_turn":
                ref_c = bsq.UnweldedBipedalStepController(
                    m_ref,
                    topo,
                    data_ref=d_ref,
                    num_steps=6,
                    stride_scale=0.68,
                    recover_steps=200,
                    heading_frame=True,
                    preserve_stance_width=True,
                    target_yaw_deg=-25.0,
                )
                ref_c.reset(0.05, data=d_ref)
                ref_u0, _ = ref_c.step_at(m_ref, d_ref, 0, 0.01)
            elif preset == "unwelded_lunar_step":
                ref_c = bsq.UnweldedBipedalStepController(
                    m_ref,
                    topo,
                    data_ref=d_ref,
                    num_steps=4,
                    stride_scale=0.60,
                    recover_steps=200,
                    heading_frame=True,
                    preserve_stance_width=True,
                    gravity_scale_gains=True,
                    friction_coeff=0.70,
                    first_shift_steps=125,
                    transfer_shift_steps=135,
                    swing_steps=60,
                )
                ref_c.reset(0.05, data=d_ref)
                ref_u0, _ = ref_c.step_at(m_ref, d_ref, 0, 0.01)
            else:
                ref_lm = lmq.UnweldedLocoManipStepper(
                    m_ref, topo, d_ref, task="tabletop"
                )
                ref_lm.reset(0.05, data=d_ref)
                ref_u0, _ = ref_lm.step_at(m_ref, d_ref, 0, 0.01)

            handle_s.model = m_s
            handle_s.data = d_s
            plugin_s.on_post_model(studio_messages.PostModelEvent(model=m_s, data=d_s))
            hist = studio_sim.SimHistory()
            uxs = studio_ux.UxState()
            studio_ux.reset_history(hist, uxs, m_s, d_s)

            ctrl_qpos: list[object] = []
            for c_i in range(n_ctrl):
                for s_i in range(5):
                    plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                    if c_i == 0 and s_i == 0:
                        self.assertLessEqual(
                            float(np.max(np.abs(d_s.ctrl[:416] - ref_u0[:416]))),
                            1e-12,
                            f"t=0 harness parity mismatch on {preset}",
                        )
                    mujoco.mj_step(m_s, d_s)
                    plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
                    studio_ux.record_history(hist, uxs, m_s, d_s)
                ctrl_qpos.append(d_s.qpos.copy())

            last_snap = handle_s.sent_snapshots[-1]
            self.assertEqual(last_snap.active_preset, preset)
            self.assertEqual(last_snap.play_mode, mode)
            if preset == "unwelded_lunar_step":
                self.assertAlmostEqual(last_snap.gravity_g, 0.165, places=3)
                self.assertEqual(last_snap.physical_covering, "elastomer_rubber")
            elif preset == "unwelded_walk_and_pick":
                self.assertEqual(last_snap.loco_manip_stage, 1)

            # Backward SimHistory scrub + resume parity (<= 1e-12 qpos diff).
            head_idx = n_ctrl * 5 - 1
            bwd_ctrl = n_ctrl - 10
            rel_idx = (bwd_ctrl * 5 + 4) - head_idx
            studio_ux.load_history_frame(hist, m_s, d_s, rel_idx)
            plugin_s.on_sim_history_scrub(
                studio_sim_history.SimHistorySnapshot(
                    size=hist.size(),
                    head_time=uxs.sim_head_time,
                    tail_time=0.0,
                    index=rel_idx,
                )
            )
            plugin_s.on_step_control(unpause_ev)
            for _ in range(5):
                plugin_s.on_pre_step(studio_messages.PreStepEvent(model=m_s, data=d_s))
                mujoco.mj_step(m_s, d_s)
                plugin_s.on_post_step(studio_messages.PostStepEvent(model=m_s, data=d_s))
            qpos_diff = float(np.max(np.abs(d_s.qpos - ctrl_qpos[bwd_ctrl + 1])))
            self.assertLessEqual(
                qpos_diff,
                1e-12,
                f"SimHistory resume drift on {preset}: {qpos_diff:.3e}",
            )

            # Verify viewer plugin consumes snapshot & buffers yaw/width traces cleanly.
            viewer = viewer_mod.AnthroViewerPlugin()
            viewer.on_state_snapshot(last_snap)
            self.assertTrue(viewer._trace_yaw_deg)
            self.assertTrue(viewer._trace_stance_w)


@unittest.skipUnless(
    HAS_MUJOCO and HAS_MJWARP_TORCH,
    "mujoco, mujoco_warp, warp, and torch are required",
)
class AnthroM20MJWarpEnvTests(unittest.TestCase):
    """CPU MJWarp vectorized environment observation parity and overflow test."""

    def test_mjwarp_vec_env_cpu_obs_parity_and_step(self) -> None:
        from rl.anthro_env import AnthroEnv
        from rl.mjwarp_vec_env import AnthroMJWarpVecEnv

        env_cpu = AnthroEnv(task="stand_balance", reset_noise_scale=0.0)
        env_mjw = AnthroMJWarpVecEnv(
            n_envs=2,
            task="stand_balance",
            reset_noise_scale=0.0,
            device="cpu",
            use_cuda_graph=False,
            seed=42,
        )
        try:
            obs_cpu, _ = env_cpu.reset(seed=42)
            obs_mjw = env_mjw.reset()[0].cpu().numpy()
            self.assertLess(float(np.max(np.abs(obs_cpu - obs_mjw))), 1e-5)

            obs_step, rew, term, trunc, metrics = env_mjw.step(
                torch.full((2, ACTION_DIM), 0.05, dtype=torch.float32)
            )
            self.assertEqual(tuple(obs_step.shape), (2, OBS_DIM))
            self.assertEqual(tuple(rew.shape), (2,))
            self.assertEqual(tuple(term.shape), (2,))
            self.assertEqual(tuple(trunc.shape), (2,))
            self.assertEqual(metrics["nonfinite_count"], 0)
            self.assertEqual(env_mjw.check_overflow()["overflow_bits"], 0)
        finally:
            env_cpu.close()
            env_mjw.close()


if __name__ == "__main__":
    unittest.main()
