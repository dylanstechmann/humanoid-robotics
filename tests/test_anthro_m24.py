"""Milestone 24 unit & integration tests (Recurrent DecoupledAnthroGRU & Showcase Clips).

Stdlib tests execute under ``PYTHONPATH=src python3 -B -m unittest discover -s tests``
with zero third-party dependencies. MuJoCo 4.1.0 / Gymnasium / PyTorch tests run
automatically whenever those optional dependencies are installed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import recurrent_actor as ra  # noqa: E402
from rl.export_policy import ACTION_DIM, OBS_DIM  # noqa: E402
from tools.anthro import export_showcase_clips as esc  # noqa: E402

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
    import torch  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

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

M24_SOURCE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "recurrent_actor.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "distill_domestic_policy.py",
    REPO_ROOT / "rl" / "distill_qp_policy.py",
    REPO_ROOT / "tools" / "anthro" / "export_showcase_clips.py",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "motion-clips.json",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "README.md",
    REPO_ROOT / "tests" / "test_anthro_m24.py",
)

POLICIES_ROOT = REPO_ROOT / "robots" / "anthro-01" / "policies"


def _discover_promoted_recurrent_policies() -> list[Path]:
    found: list[Path] = []
    if not POLICIES_ROOT.is_dir():
        return found
    for p in sorted(POLICIES_ROOT.rglob("*.json")):
        if p.name.endswith("_parity_fixture.json"):
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(raw, dict) and raw.get("schema") == ra.RECURRENT_POLICY_SCHEMA:
            found.append(p)
    return found


class AnthroM24StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 24 hygiene, recurrent actor, and showcase clip bundle tests."""

    def test_m24_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M24_SOURCE_FILES:
            self.assertTrue(path.is_file(), f"Missing M24 file: {path}")
            text = path.read_text(encoding="utf-8")
            try:
                text.encode("ascii")
            except UnicodeEncodeError as exc:
                self.fail(f"Non-ASCII byte in {path.name}: {exc}")
            self.assertIsNone(
                FORBIDDEN_PATH_RE.search(text),
                f"Host-specific path leaked into {path.name}",
            )

    def test_recurrent_actor_pure_stdlib_schema_and_state_evolution(self) -> None:
        for obs_dim in (OBS_DIM, OBS_DIM + 16):
            pol = ra.make_synthetic_recurrent_policy_stdlib(
                obs_dim=obs_dim, bal_dim=16, man_dim=16, seed=24
            )
            ra.validate_recurrent_policy_dict(pol)
            self.assertEqual(pol["schema"], ra.RECURRENT_POLICY_SCHEMA)
            self.assertTrue(pol["simulation_only"])
            self.assertFalse(pol["physical_operation_authorized"])
            self.assertFalse(pol["manufacturing_release"])
            self.assertFalse(pol["protective_functions_qualified"])

            obs_a = [0.15 * math.sin(0.1 * i) for i in range(obs_dim)]
            obs_b = [0.25 * math.cos(0.07 * i) for i in range(obs_dim)]
            st0 = ra.init_recurrent_hidden_stdlib(pol)
            act0, st1 = ra.infer_recurrent_step_stdlib(pol, obs_a, st0)
            act1, st2 = ra.infer_recurrent_step_stdlib(pol, obs_b, st1)
            self.assertEqual(len(act0), ACTION_DIM)
            self.assertEqual(len(act1), ACTION_DIM)
            self.assertTrue(all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in act0))
            self.assertTrue(all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in act1))
            # Hidden state evolves across timesteps for both decoupled branches.
            for bname in ("balance", "manip"):
                self.assertGreater(
                    max(abs(a - b) for a, b in zip(st1[bname], st2[bname], strict=True)), 1e-4
                )
            # Resetting hidden state reproduces exact bit-identical step-0 action.
            act0_repeat, _ = ra.infer_recurrent_step_stdlib(
                pol, obs_a, ra.init_recurrent_hidden_stdlib(pol)
            )
            self.assertEqual(act0, act0_repeat)

    def test_showcase_clips_bundle_stdlib_budget_and_safety(self) -> None:
        bundle_path = esc.DEFAULT_SHOWCASE_PATH
        self.assertTrue(bundle_path.is_file(), f"Missing showcase bundle: {bundle_path}")
        raw_bytes = bundle_path.read_bytes()
        self.assertLessEqual(len(raw_bytes), esc.MAX_BUNDLE_BYTES)
        raw_text = raw_bytes.decode("ascii")
        bundle = json.loads(raw_text)
        summary = esc.validate_showcase_clips_bundle(
            bundle, raw_bytes=len(raw_bytes), raw_text=raw_text
        )
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["clip_count"], len(esc.REQUIRED_CLIP_IDS))
        self.assertLessEqual(summary["size_bytes"], esc.MAX_BUNDLE_BYTES)
        self.assertLessEqual(summary["max_qpos_quant_err"], esc.MAX_QPOS_QUANT_ERR)
        for cid in esc.REQUIRED_CLIP_IDS:
            self.assertIn(cid, summary["clips"])
            self.assertTrue(
                summary["clips"][cid]["passed"],
                f"Showcase clip {cid} recorded with passed=False",
            )

    def test_promoted_recurrent_policies_ascii_and_stdlib_parity(self) -> None:
        """Verify ASCII, host-path hygiene, schema, and fixture contracts across policies.

        Full 16-step pure-Python sequential replay across all 9/9 promoted
        recurrent policies is centralized in ``tests/test_anthro_m35.py`` to
        avoid redundant 3x CI replay overhead across M24/M33/M35.
        """
        if not POLICIES_ROOT.is_dir():
            return
        for pol_path in sorted(POLICIES_ROOT.rglob("*.json")):
            if pol_path.name.endswith("_parity_fixture.json"):
                continue
            raw = pol_path.read_text(encoding="utf-8")
            try:
                pol = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not (isinstance(pol, dict) and pol.get("schema") == ra.RECURRENT_POLICY_SCHEMA):
                continue
            fix_path = pol_path.with_name(f"{pol_path.stem}_parity_fixture.json")
            self.assertTrue(fix_path.is_file(), f"Missing parity fixture for {pol_path.name}")
            self.assertTrue(raw.isascii(), f"Non-ASCII in {pol_path.name}")
            self.assertIsNone(FORBIDDEN_PATH_RE.search(raw))
            raw_fix = fix_path.read_text(encoding="utf-8")
            self.assertTrue(raw_fix.isascii(), f"Non-ASCII in {fix_path.name}")
            self.assertIsNone(FORBIDDEN_PATH_RE.search(raw_fix))
            fix = json.loads(raw_fix)
            ra.validate_recurrent_policy_dict(pol)
            self.assertTrue(fix["passed"])
            self.assertGreaterEqual(int(fix["seq_steps"]), 16)
            self.assertLess(float(fix["max_abs_diff_stdlib_vs_numpy"]), 1e-5)


@unittest.skipUnless(HAS_MUJOCO, "MuJoCo 4.1.0 and NumPy required")
class AnthroM24PhysicsAndRecurrentTests(unittest.TestCase):
    """NumPy/PyTorch/MuJoCo 4.1.0 Milestone 24 recurrent parity and showcase clip tests."""

    def test_recurrent_actor_stdlib_vs_numpy_16step_parity_and_state_restore(self) -> None:
        for obs_dim in (OBS_DIM, OBS_DIM + 16):
            pol = ra.make_synthetic_recurrent_policy_stdlib(
                obs_dim=obs_dim, bal_dim=24, man_dim=24, seed=24
            )
            fix = ra.verify_recurrent_policy_parity(pol, seq_steps=16, seed=24)
            self.assertTrue(fix["passed"])
            self.assertLess(float(fix["max_abs_diff_stdlib_vs_numpy"]), 1e-6)
            replay_err = ra.verify_recurrent_parity_fixture_stdlib(pol, fix)
            self.assertLess(replay_err, 1e-6)

            # Verify exact capture_state / restore_state rewind determinism.
            comp = ra.compile_recurrent_policy_numpy(pol)
            comp.reset()
            rng = np.random.default_rng(24)
            obs_seq = [rng.normal(0.0, 0.5, size=(obs_dim,)).astype(np.float32) for _ in range(6)]
            for k in range(3):
                comp.step(obs_seq[k])
            snap = comp.capture_state()
            tail_a = [comp.step(obs_seq[k]).copy() for k in range(3, 6)]
            comp.restore_state(snap)
            tail_b = [comp.step(obs_seq[k]).copy() for k in range(3, 6)]
            for a, b in zip(tail_a, tail_b, strict=True):
                self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for 3-way GRU parity test")
    def test_recurrent_actor_torch_3way_parity_and_bptt_smoke(self) -> None:
        obs_dim = OBS_DIM + 16
        trainer = ra.DecoupledGRUSequenceTrainer(
            obs_dim, bal_dim=32, man_dim=32, seed=24, device="cpu"
        )
        rng = np.random.default_rng(24)
        ep_obs = [rng.normal(0.0, 0.5, size=(40, obs_dim)).astype(np.float32) for _ in range(2)]
        ep_act = [rng.uniform(0.05, 0.35, size=(40, ACTION_DIM)).astype(np.float32) for _ in range(2)]
        f0_w = np.ones((ACTION_DIM,), dtype=np.float32)
        lb, lm = trainer.train_episodes(
            ep_obs, ep_act, f0_w, epochs=2, ep_batch_size=2, chunk_len=20, lr=1e-3, rng=rng
        )
        self.assertTrue(math.isfinite(lb) and math.isfinite(lm))

        pol = ra.build_recurrent_policy_dict(
            task="modular_plastic_assembly",
            task_family="assembly",
            obs_dim=obs_dim,
            branches=trainer.export_branches(),
            obs_mean=np.zeros((obs_dim,), dtype=np.float32),
            obs_std=np.ones((obs_dim,), dtype=np.float32),
        )
        fix = ra.verify_recurrent_policy_parity(pol, seq_steps=16, seed=24)
        self.assertTrue(fix["passed"])
        self.assertLess(float(fix["max_abs_diff_stdlib_vs_numpy"]), 1e-5)

        # 3-way check against PyTorch forward pass over 16 sequential steps.
        seq_np = rng.normal(0.0, 0.5, size=(1, 16, obs_dim)).astype(np.float32)
        trainer.model.eval()
        with torch.no_grad():
            pt_out, _, _ = trainer.model(torch.from_numpy(seq_np))
        pt_np = np.clip(pt_out.numpy()[0], 0.0, 1.0)
        comp = ra.compile_recurrent_policy_numpy(pol)
        comp.reset()
        max_pt_vs_np = 0.0
        for t in range(16):
            np_out = comp.step(seq_np[0, t])
            max_pt_vs_np = max(max_pt_vs_np, float(np.max(np.abs(pt_np[t] - np_out))))
        self.assertLess(max_pt_vs_np, 1e-5)

    @unittest.skipUnless(HAS_GYMNASIUM, "Gymnasium required for showcase neural clip test")
    def test_showcase_clip_live_roundtrip_soccer_goalie(self) -> None:
        clip = esc._record_soccer_goalie_save(num_frames=12)
        self.assertEqual(clip["clip_id"], "soccer_goalie_save")
        self.assertEqual(clip["controller_type"], "neural_mlp")
        self.assertTrue(clip["metrics"]["passed"])
        self.assertLessEqual(float(clip["max_qpos_quant_err"]), esc.MAX_QPOS_QUANT_ERR)
        qpos_frames, prop_poses = esc.decode_clip_frames_stdlib(clip)
        self.assertEqual(len(qpos_frames), 12)
        self.assertEqual(len(prop_poses["soccer_ball"]), 12)

    @unittest.skipUnless(HAS_GYMNASIUM, "Gymnasium required for promoted recurrent rollout check")
    def test_promoted_recurrent_policies_float64_rollouts(self) -> None:
        from rl.distill_assembly_policy import evaluate_assembly_policy
        from rl.distill_domestic_policy import evaluate_domestic_policy_float64
        from rl.distill_qp_policy import _evaluate_student_closed_loop
        from rl.export_policy import DEFAULT_PHYSICS_XML_PATH

        for pol_path in _discover_promoted_recurrent_policies():
            pol = json.loads(pol_path.read_text(encoding="ascii"))
            task = str(pol["task"])
            fam = str(pol.get("task_family", ""))
            if fam == "domestic":
                ev = evaluate_domestic_policy_float64(pol, task=task)
                self.assertTrue(ev["passed"], f"Promoted {pol_path.name} failed float64 eval: {ev}")
            elif fam == "assembly":
                ev = evaluate_assembly_policy(pol, task=task)
                self.assertTrue(ev["passed"], f"Promoted {pol_path.name} failed float64 eval: {ev}")
            elif task in ("stand_balance", "bipedal_step"):
                ev = _evaluate_student_closed_loop(
                    pol,
                    task=task,
                    physics_xml=DEFAULT_PHYSICS_XML_PATH,
                    eval_episodes=3,
                    eval_steps=720 if task == "bipedal_step" else 500,
                    frame_skip=5,
                    seed=24,
                    gait_period_s=7.2,
                )
                self.assertEqual(
                    int(ev["collapsed_episodes"]),
                    0,
                    f"Promoted {pol_path.name} collapsed in float64 eval: {ev}",
                )


if __name__ == "__main__":
    unittest.main()
