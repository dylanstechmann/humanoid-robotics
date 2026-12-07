"""Acceptance tests for Anthro-01 RL batch rollout, rendering, and MJWarp parity (R4).

Stdlib tests execute under ``PYTHONPATH=src python3 -B -m unittest discover -s tests``
with zero third-party dependencies. MuJoCo, Gymnasium, and MJWarp tests run
automatically whenever those packages are importable.
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import sys
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    from rl.batch_rollout import (
        _compile_numpy_policy,
        _infer_policy_batch_numpy,
        evaluate_policy_batch,
        run_stateless_rollout,
    )
    from rl.export_policy import CONTACT_THRESHOLD_N, infer_policy_numpy

    HAS_MUJOCO_NUMPY = True
except ImportError:
    mujoco = None
    np = None
    _compile_numpy_policy = None
    _infer_policy_batch_numpy = None
    evaluate_policy_batch = None
    run_stateless_rollout = None
    CONTACT_THRESHOLD_N = 1.0
    infer_policy_numpy = None
    HAS_MUJOCO_NUMPY = False

try:
    import gymnasium  # type: ignore[import-not-found]  # noqa: F401
    from rl.anthro_env import AnthroEnv

    HAS_RL_RENDER_DEPS = HAS_MUJOCO_NUMPY
except ImportError:
    AnthroEnv = None
    HAS_RL_RENDER_DEPS = False

try:
    import mujoco_warp as mjw  # type: ignore[import-not-found]  # noqa: F401
    import warp as wp  # type: ignore[import-not-found]  # noqa: F401
    from rl.benchmark_mjwarp_scaling import (
        SCALING_SCHEMA,
        benchmark_mjwarp_scaling,
        parse_nworlds,
    )
    from rl.parity_mjwarp import (
        REQUIRED_REPORTED_FIELDS,
        _build_initial_standing_states,
        capacities,
        check_overflow,
        put_batched,
        run_level1_forward_parity,
        run_level2_step_parity,
    )

    HAS_MJWARP = HAS_MUJOCO_NUMPY
except ImportError:
    mjw = None
    wp = None
    SCALING_SCHEMA = ""
    benchmark_mjwarp_scaling = None
    parse_nworlds = None
    REQUIRED_REPORTED_FIELDS = ()
    _build_initial_standing_states = None
    capacities = None
    check_overflow = None
    put_batched = None
    run_level1_forward_parity = None
    run_level2_step_parity = None
    HAS_MJWARP = False

BATCH_ROLLOUT_PATH = REPO_ROOT / "rl" / "batch_rollout.py"
PARITY_MJWARP_PATH = REPO_ROOT / "rl" / "parity_mjwarp.py"
SCALING_MJWARP_PATH = REPO_ROOT / "rl" / "benchmark_mjwarp_scaling.py"
ANTHRO_ENV_PATH = REPO_ROOT / "rl" / "anthro_env.py"
RL_README_PATH = REPO_ROOT / "rl" / "README.md"
SMOKE_POLICY_PATH = (
    REPO_ROOT / "robots" / "anthro-01" / "policies" / "smoke_untrained.json"
)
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


def _extract_pep723_deps(py_path: Path) -> list[str]:
    text = py_path.read_text(encoding="utf-8")
    block = re.search(r"# /// script\n(.*?)# ///", text, flags=re.DOTALL)
    if block is None:
        return []
    return re.findall(r'#\s+"([^"]+)"', block.group(1))


class AnthroRLToolsStdlibTests(unittest.TestCase):
    def test_m4_files_exist_pure_ascii_and_zero_host_paths(self) -> None:
        paths = (
            BATCH_ROLLOUT_PATH,
            PARITY_MJWARP_PATH,
            SCALING_MJWARP_PATH,
            ANTHRO_ENV_PATH,
            RL_README_PATH,
            Path(__file__).resolve(),
        )
        for path in paths:
            self.assertTrue(path.is_file(), f"Missing expected RL tool file: {path}")
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII character in {path.name}")
            match = FORBIDDEN_PATH_RE.search(raw)
            self.assertIsNone(
                match, f"Forbidden host path substring in {path.name}: {match}"
            )

    def test_rl_readme_documents_batch_rollout_and_parity_mjwarp(self) -> None:
        readme_text = RL_README_PATH.read_text(encoding="utf-8")
        for token in (
            "rl/batch_rollout.py",
            "evaluate_policy_batch",
            "run_stateless_rollout",
            "--pelvis-weld-stand",
            "--terminate-on-collapse",
            "rl/parity_mjwarp.py",
            "rl/benchmark_mjwarp_scaling.py",
            "run_level1_forward_parity",
            "run_level2_step_parity",
            "capacities",
            "check_overflow",
            "--resume-model",
            "--imitation-weights",
            "-RunBatchEval",
            "render_mode",
        ):
            self.assertIn(
                token,
                readme_text,
                f"rl/README.md missing documentation token: {token}",
            )

    def test_pep723_headers_pin_mujoco_4_1_0_and_env_no_gl_mutation(self) -> None:
        batch_deps = _extract_pep723_deps(BATCH_ROLLOUT_PATH)
        parity_deps = _extract_pep723_deps(PARITY_MJWARP_PATH)
        scaling_deps = _extract_pep723_deps(SCALING_MJWARP_PATH)
        self.assertIn("mujoco==4.1.0", batch_deps)
        self.assertIn("mujoco==4.1.0", parity_deps)
        self.assertIn("mujoco==4.1.0", scaling_deps)
        self.assertTrue(any(d.startswith("mujoco-warp") for d in parity_deps))
        self.assertTrue(any(d.startswith("warp-lang") for d in parity_deps))
        self.assertTrue(any(d.startswith("mujoco-warp") for d in scaling_deps))
        self.assertTrue(any(d.startswith("warp-lang") for d in scaling_deps))

        env_src = ANTHRO_ENV_PATH.read_text(encoding="utf-8")
        tree = ast.parse(env_src, filename=str(ANTHRO_ENV_PATH))
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript):
                target = ast.unparse(node.value)
                if target in ("os.environ", "environ"):
                    self.fail(f"anthro_env.py must not subscript {target}")
            elif isinstance(node, ast.Call):
                fn = ast.unparse(node.func)
                if fn in ("os.putenv", "os.unsetenv", "os.environ.setdefault"):
                    self.fail(f"anthro_env.py must not call {fn}")


@unittest.skipUnless(HAS_MUJOCO_NUMPY, "mujoco and numpy are required")
class AnthroRLBatchAndRenderTests(unittest.TestCase):
    def test_evaluate_policy_batch_smoke_untrained(self) -> None:
        report = evaluate_policy_batch(
            SMOKE_POLICY_PATH,
            task="stand_balance",
            n_envs=2,
            steps=10,
            nthread=2,
            seed=42,
        )
        self.assertEqual(report["schema"], "humanoid-robotics/anthro-batch-eval/1")
        self.assertTrue(report["all_finite"])
        self.assertTrue(report["simulation_only"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["manufacturing_release"])
        self.assertEqual(report["quality"], "smoke_untrained")
        self.assertEqual(report["completed_env_steps"], 20)
        self.assertTrue(math.isfinite(report["mean_com_z"]))
        self.assertTrue(math.isfinite(report["min_com_z"]))
        self.assertGreater(report["mean_com_z"], 0.0)
        self.assertGreaterEqual(report["r_foot_duty_cycle"], 0.0)
        self.assertLessEqual(report["r_foot_duty_cycle"], 1.0)
        self.assertGreaterEqual(report["l_foot_duty_cycle"], 0.0)
        self.assertLessEqual(report["l_foot_duty_cycle"], 1.0)
        self.assertGreater(report["steps_per_sec"], 0.0)

    def test_run_stateless_rollout_returns_finite_trajectories(self) -> None:
        report = run_stateless_rollout(n_envs=2, steps=5, ctrl_value=0.05, seed=42)
        self.assertEqual(
            report["schema"], "humanoid-robotics/anthro-stateless-rollout/1"
        )
        self.assertTrue(report["all_finite"])
        self.assertTrue(report["simulation_only"])
        self.assertEqual(report["state_shape"][:2], [2, 5])
        self.assertEqual(report["sensordata_shape"][:2], [2, 5])
        self.assertTrue(math.isfinite(report["mean_root_z"]))
        self.assertTrue(math.isfinite(report["min_root_z"]))
        self.assertGreater(report["steps_per_sec"], 0.0)

    def test_evaluate_policy_batch_track_gait_and_seed_determinism(self) -> None:
        r1 = evaluate_policy_batch(
            SMOKE_POLICY_PATH,
            task="track_reference_gait",
            n_envs=2,
            steps=10,
            nthread=2,
            seed=42,
        )
        r2 = evaluate_policy_batch(
            SMOKE_POLICY_PATH,
            task="track_reference_gait",
            n_envs=2,
            steps=10,
            nthread=2,
            seed=42,
        )
        self.assertTrue(r1["all_finite"])
        self.assertEqual(r1["task"], "track_reference_gait")
        self.assertEqual(r1["completed_env_steps"], 20)
        self.assertAlmostEqual(r1["mean_com_z"], r2["mean_com_z"], places=12)
        self.assertAlmostEqual(r1["min_com_z"], r2["min_com_z"], places=12)
        self.assertAlmostEqual(
            r1["r_foot_duty_cycle"], r2["r_foot_duty_cycle"], places=12
        )
        self.assertAlmostEqual(
            r1["l_foot_duty_cycle"], r2["l_foot_duty_cycle"], places=12
        )

    def test_evaluate_policy_batch_pelvis_weld_and_early_termination(self) -> None:
        weld_report = evaluate_policy_batch(
            SMOKE_POLICY_PATH,
            task="stand_balance",
            n_envs=2,
            steps=30,
            nthread=2,
            seed=42,
            pelvis_weld_stand=True,
            terminate_on_collapse=True,
        )
        self.assertTrue(weld_report["all_finite"])
        self.assertTrue(weld_report["pelvis_weld_stand"])
        self.assertEqual(weld_report["collapsed_envs"], 0)
        self.assertEqual(weld_report["completed_env_steps"], 60)
        self.assertGreater(weld_report["min_com_z"], 0.90)

        stateless_weld = run_stateless_rollout(
            n_envs=2,
            steps=10,
            ctrl_value=0.05,
            seed=42,
            pelvis_weld_stand=True,
        )
        self.assertTrue(stateless_weld["all_finite"])
        self.assertTrue(stateless_weld["pelvis_weld_stand"])
        self.assertAlmostEqual(stateless_weld["min_root_z"], 0.9455, delta=0.01)

        collapse_report = evaluate_policy_batch(
            SMOKE_POLICY_PATH,
            task="stand_balance",
            n_envs=2,
            steps=100,
            nthread=2,
            seed=42,
            pelvis_weld_stand=False,
            terminate_on_collapse=True,
        )
        self.assertTrue(collapse_report["all_finite"])
        self.assertTrue(collapse_report["terminate_on_collapse"])
        self.assertEqual(collapse_report["collapsed_envs"], 2)
        self.assertLess(collapse_report["mean_episode_length"], 100.0)
        self.assertLess(collapse_report["completed_env_steps"], 200)

        # Verify collapsed envs are frozen via subset stepping (ids=) once they collapse.
        import rl.batch_rollout as batch_rollout_mod

        step_ids_seen: list[object] = []
        orig_step = batch_rollout_mod.batch.Batch.step

        def _spy_step(batch_self: object, *args: object, **kwargs: object) -> object:
            step_ids_seen.append(kwargs.get("ids"))
            return orig_step(batch_self, *args, **kwargs)

        with mock.patch.object(
            batch_rollout_mod.batch.Batch, "step", autospec=True, side_effect=_spy_step
        ):
            subset_report = evaluate_policy_batch(
                SMOKE_POLICY_PATH,
                task="stand_balance",
                n_envs=4,
                steps=80,
                nthread=2,
                seed=42,
                reset_noise_scale=0.02,
                terminate_on_collapse=True,
            )
        self.assertTrue(subset_report["all_finite"])
        self.assertEqual(subset_report["collapsed_envs"], 4)
        self.assertGreater(len(step_ids_seen), 0)
        # If envs collapsed on staggered steps, subset ids arrays must have been passed.
        if len(set(subset_report["episode_lengths"])) > 1:
            self.assertTrue(
                any(ids is not None and len(ids) < 4 for ids in step_ids_seen),
                "Expected Batch.step(ids=...) subset stepping for active envs only",
            )

    @unittest.skipUnless(HAS_RL_RENDER_DEPS, "gymnasium, mujoco, and numpy are required")
    def test_batch_rollout_matches_anthro_env_obs_and_metrics(self) -> None:
        policy_dict = json.loads(SMOKE_POLICY_PATH.read_text(encoding="utf-8"))
        compiled = _compile_numpy_policy(policy_dict)

        batch_report = evaluate_policy_batch(
            SMOKE_POLICY_PATH,
            task="stand_balance",
            n_envs=1,
            steps=10,
            nthread=1,
            seed=42,
            reset_noise_scale=0.0,
        )

        env = AnthroEnv(task="stand_balance", reset_noise_scale=0.0)
        try:
            obs, _ = env.reset(seed=42)
            com_zs: list[float] = []
            r_hits = 0
            l_hits = 0
            for _ in range(10):
                batched_act = _infer_policy_batch_numpy(compiled, obs[None, :])[0]
                single_act = infer_policy_numpy(policy_dict, obs)
                self.assertLess(
                    float(np.max(np.abs(batched_act - single_act))),
                    1e-6,
                )
                obs, _, _, _, _ = env.step(batched_act)
                com_zs.append(float(env.data.body("Full Body").subtree_com[2]))
                r_touch = float(env.data.sensor("r_foot").data[0]) + float(
                    env.data.sensor("r_toes").data[0]
                )
                l_touch = float(env.data.sensor("l_foot").data[0]) + float(
                    env.data.sensor("l_toes").data[0]
                )
                if r_touch > CONTACT_THRESHOLD_N:
                    r_hits += 1
                if l_touch > CONTACT_THRESHOLD_N:
                    l_hits += 1
        finally:
            env.close()

        self.assertAlmostEqual(
            batch_report["mean_com_z"], float(np.mean(com_zs)), delta=1e-5
        )
        self.assertAlmostEqual(
            batch_report["min_com_z"], float(np.min(com_zs)), delta=1e-5
        )
        self.assertAlmostEqual(
            batch_report["r_foot_duty_cycle"], r_hits / 10.0, delta=1e-5
        )
        self.assertAlmostEqual(
            batch_report["l_foot_duty_cycle"], l_hits / 10.0, delta=1e-5
        )

    @unittest.skipUnless(HAS_RL_RENDER_DEPS, "gymnasium, mujoco, and numpy are required")
    def test_anthro_env_lazy_rgb_array_render_and_cleanup(self) -> None:
        gl_before = os.environ.get("MUJOCO_GL")

        no_render_env = AnthroEnv(task="stand_balance", render_mode=None)
        try:
            no_render_env.reset(seed=42)
            self.assertIsNone(no_render_env.render())
            self.assertIsNone(no_render_env._renderer)
        finally:
            no_render_env.close()

        env = AnthroEnv(
            task="stand_balance",
            render_mode="rgb_array",
            render_width=160,
            render_height=120,
        )
        try:
            self.assertIsNone(env._renderer)
            env.reset(seed=42)
            try:
                frame = env.render()
            except Exception as exc:  # pragma: no cover - headless GL fallback guard
                if os.environ.get("ANTHRO_REQUIRE_RENDER") == "1":
                    raise
                self.skipTest(f"Offscreen GL renderer unavailable: {exc}")
                return
            self.assertIsNotNone(env._renderer)
            self.assertIsNotNone(frame)
            assert frame is not None
            self.assertEqual(frame.shape, (120, 160, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(float(np.std(frame)), 0.0)
        finally:
            env.close()
        self.assertIsNone(env._renderer)
        self.assertEqual(os.environ.get("MUJOCO_GL"), gl_before)

    @unittest.skipUnless(HAS_RL_RENDER_DEPS, "gymnasium, mujoco, and numpy are required")
    def test_anthro_require_render_env_raises_instead_of_skipping(self) -> None:
        def _fake_render(env_self: object) -> None:
            if getattr(env_self, "render_mode", None) is None:
                return None
            raise RuntimeError("simulated GL failure")

        with (
            mock.patch.dict(os.environ, {"ANTHRO_REQUIRE_RENDER": "1"}, clear=False),
            mock.patch.object(AnthroEnv, "render", autospec=True, side_effect=_fake_render),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated GL failure"):
                self.test_anthro_env_lazy_rgb_array_render_and_cleanup()

        env_without_require = dict(os.environ)
        env_without_require.pop("ANTHRO_REQUIRE_RENDER", None)
        with (
            mock.patch.dict(os.environ, env_without_require, clear=True),
            mock.patch.object(AnthroEnv, "render", autospec=True, side_effect=_fake_render),
        ):
            with self.assertRaises(unittest.SkipTest):
                self.test_anthro_env_lazy_rgb_array_render_and_cleanup()


@unittest.skipUnless(HAS_MJWARP, "mujoco, mujoco_warp, warp, and numpy are required")
class AnthroRLMJWarpParityTests(unittest.TestCase):
    def test_capacities_and_overflow_check(self) -> None:
        mjm = mujoco.MjModel.from_xml_path(str(PHYSICS_XML_PATH))
        states, _ = _build_initial_standing_states(mjm, steps=2, ctrl=0.05)
        nconmax, njmax = capacities(states)
        max_ncon = max(int(s.ncon) for s in states)
        max_nefc = max(int(s.nefc) for s in states)
        self.assertGreaterEqual(nconmax, max(64, 2 * max_ncon))
        self.assertGreaterEqual(njmax, max(512, 2 * max_nefc))

        m, d = put_batched(mjm, states, nconmax=nconmax, njmax=njmax, device="cpu")
        with wp.ScopedDevice("cpu"):
            mjw.forward(m, d)
        ov = check_overflow(d)
        for key in (
            "nacon",
            "naconmax",
            "max_nefc",
            "njmax",
            "overflow_bits",
            "iteration_cap_hit",
        ):
            self.assertIn(key, ov)
        self.assertEqual(ov["overflow_bits"], 0)
        self.assertLessEqual(ov["nacon"], ov["naconmax"])
        self.assertLessEqual(ov["max_nefc"], ov["njmax"])

        # Negative test: undersized nconmax across 2 worlds triggers check_overflow RuntimeError.
        m_small, d_small = put_batched(
            mjm,
            [states[0], states[0]],
            nconmax=max(1, int(states[0].ncon)),
            njmax=max(1, int(states[0].nefc)),
            device="cpu",
        )
        with wp.ScopedDevice("cpu"):
            mjw.forward(m_small, d_small)
        with self.assertRaises(RuntimeError):
            check_overflow(d_small)

    def test_level1_forward_and_level2_step_parity_cpu(self) -> None:
        mjm = mujoco.MjModel.from_xml_path(str(PHYSICS_XML_PATH))
        states, ctrls = _build_initial_standing_states(mjm, steps=3, ctrl=0.05)

        l1 = run_level1_forward_parity(
            states[:2], ctrl=0.05, model=mjm, device="cpu"
        )
        self.assertEqual(l1["schema"], "humanoid-robotics/anthro-mjwarp-level1/1")
        self.assertEqual(l1["device"], "cpu")
        self.assertEqual(l1["overflow"]["overflow_bits"], 0)
        self.assertTrue(l1["required_fields_within_tolerance"])
        self.assertTrue(l1["simulation_only"])
        self.assertFalse(l1["physical_operation_authorized"])
        self.assertFalse(l1["manufacturing_release"])
        for fname in REQUIRED_REPORTED_FIELDS:
            entry = l1["fields"][fname]
            self.assertTrue(entry["within_tolerance"], fname)
            self.assertFalse(entry["non_finite"], fname)
            self.assertTrue(math.isfinite(entry["max_norm_err"]), fname)
            self.assertTrue(math.isfinite(entry["max_abs_err"]), fname)

        l2 = run_level2_step_parity(
            states[:3], ctrls[:3], model=mjm, device="cpu"
        )
        self.assertEqual(l2["schema"], "humanoid-robotics/anthro-mjwarp-level2/1")
        self.assertEqual(l2["device"], "cpu")
        self.assertEqual(l2["n_steps"], 3)
        self.assertEqual(l2["overflow"]["overflow_bits"], 0)
        self.assertFalse(l2["summary"]["non_finite"])
        self.assertTrue(l2["summary"]["all_steps_within_tolerance"])
        self.assertLessEqual(l2["summary"]["max_qpos_norm"], 1.0)
        self.assertLessEqual(l2["summary"]["max_qvel_norm"], 1.0)
        self.assertLessEqual(l2["summary"]["max_qacc_norm"], 1.0)
        self.assertTrue(l2["simulation_only"])
        self.assertFalse(l2["physical_operation_authorized"])
        self.assertFalse(l2["manufacturing_release"])

        # Rolling-reference Level 2 mode (len(states) == 1).
        l2_rolling = run_level2_step_parity(
            [states[0]], ctrls[:3], model=mjm, device="cpu"
        )
        self.assertEqual(l2_rolling["n_steps"], 3)
        self.assertEqual(l2_rolling["overflow"]["overflow_bits"], 0)
        self.assertFalse(l2_rolling["summary"]["non_finite"])
        self.assertTrue(l2_rolling["summary"]["all_steps_within_tolerance"])

    def test_level1_non_finite_state_sets_non_finite_and_rejects(self) -> None:
        mjm = mujoco.MjModel.from_xml_path(str(PHYSICS_XML_PATH))
        states, _ = _build_initial_standing_states(mjm, steps=1, ctrl=0.05)
        states[0].qvel[0] = float("nan")
        l1_nan = run_level1_forward_parity(
            states[:1], ctrl=0.05, model=mjm, device="cpu"
        )
        self.assertFalse(l1_nan["required_fields_within_tolerance"])
        self.assertTrue(l1_nan["fields"]["qacc"]["non_finite"])
        self.assertFalse(l1_nan["fields"]["qacc"]["within_tolerance"])
        # Report remains strictly JSON-serializable without NaN literals.
        json_text = json.dumps(l1_nan, allow_nan=False)
        self.assertTrue(json_text.isascii())

    def test_benchmark_mjwarp_scaling_cpu_smoke(self) -> None:
        self.assertEqual(parse_nworlds("1, 2, 4"), (1, 2, 4))
        with self.assertRaises(ValueError):
            parse_nworlds("0")
        with self.assertRaises(ValueError):
            parse_nworlds("")
        with self.assertRaises(ValueError):
            benchmark_mjwarp_scaling(nworlds=(1,), ctrl=float("nan"), device="cpu")
        with self.assertRaises(ValueError):
            benchmark_mjwarp_scaling(nworlds=(1,), ctrl=float("inf"), device="cpu")
        with self.assertRaises(ValueError):
            benchmark_mjwarp_scaling(nworlds=(1,), nconmax=0, device="cpu")
        with self.assertRaises(ValueError):
            benchmark_mjwarp_scaling(nworlds=(1,), njmax=0, device="cpu")
        self.assertFalse(
            (REPO_ROOT / "MUJOCO_LOG.TXT").exists(),
            "Invalid ctrl validation must fail before invoking MuJoCo",
        )

        report = benchmark_mjwarp_scaling(
            nworlds=(1, 2),
            steps=2,
            warmup_steps=1,
            ctrl=0.05,
            device="cpu",
        )
        self.assertEqual(report["schema"], SCALING_SCHEMA)
        self.assertEqual(report["device"], "cpu")
        self.assertFalse(report["use_cuda_graph"])
        self.assertTrue(report["all_finite"])
        self.assertTrue(report["simulation_only"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["manufacturing_release"])
        self.assertEqual([r["nworld"] for r in report["results"]], [1, 2])
        for row in report["results"]:
            self.assertTrue(row["all_finite"])
            self.assertEqual(row["overflow"]["overflow_bits"], 0)
            self.assertGreater(row["env_steps_per_sec"], 0.0)
            self.assertGreater(row["sim_realtime_factor"], 0.0)
        self.assertGreater(report["peak_env_steps_per_sec"], 0.0)
        json_text = json.dumps(report, allow_nan=False)
        self.assertTrue(json_text.isascii())


if __name__ == "__main__":
    unittest.main()
