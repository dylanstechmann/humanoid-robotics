"""Milestone 30 verification tests: physics-informed bilateral-SVD torque-space
closed-loop ES/ARS fine-tuning (frozen balance branch, orthonormal moment-arm
torque basis U_torque and GRU manifold bases V_h / V_enc, bit-exact MuJoCo
state-checkpointed rollout parity, zero-schema-change algebraic folding with
< 1e-5 16-step stdlib-vs-NumPy parity), upgraded zero-QP floating-base
modular_plastic_assembly recurrent GRU (3/3 canonical, 9/12 = 75.0% unseen
seed=9001 -- 2.25x over M24's 4/12 -- 12/12 upright 0.0 N tether, 12/12 flat),
and refreshed 13-clip showcase bundle validation.

Pure-stdlib tests run with zero third-party dependencies in CI's stdlib job.
MuJoCo 4.1.0 / Gymnasium tests run in CI's physics job and skip cleanly when
MuJoCo or NumPy is unavailable.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import recurrent_actor as ra  # noqa: E402
from tools.anthro import promote_recurrent_policy as prp  # noqa: E402

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

M30_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "physics_ml_utils.py",
    REPO_ROOT / "rl" / "finetune_recurrent_es.py",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "motion-clips.json",
    REPO_ROOT / "tests" / "test_anthro_m30.py",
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
    "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json",
)


class AnthroM30StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 30 tests: hygiene, ES APIs, promoted assembly GRU & showcase."""

    def test_m30_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M30_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M30 file: {path}")
            text = path.read_text(encoding="utf-8")
            # Existing legacy README.md / docs may contain older UTF-8 punctuation outside M30;
            # strictly enforce pure ASCII on all M30 code/json/test artifacts and zero host paths everywhere.
            if path.suffix in (".py", ".json"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m30_torque_synergy_and_es_api_contracts(self) -> None:
        pmu_src = (REPO_ROOT / "rl" / "physics_ml_utils.py").read_text(encoding="ascii")
        self.assertIn("def build_manip_torque_synergy_basis(", pmu_src)

        es_src = (REPO_ROOT / "rl" / "finetune_recurrent_es.py").read_text(encoding="ascii")
        for token in (
            "def compute_es_param_layout(",
            "def unpack_manip_es_delta(",
            "def fold_manip_es_delta_into_policy(",
            "def build_gru_manifold_bases(",
            "def finetune_recurrent_es(",
            "--hidden-rank",
            "--enc-rank",
            "--recenter-on-best",
            "--train-batch-rand",
            "--canon-weight",
            "mjSTATE_WARMSTART",
        ):
            self.assertIn(token, es_src, f"Missing expected M30 token {token!r}")

    def test_promoted_m30_assembly_gru_zero_demotions_and_showcase(self) -> None:
        from tools.anthro import export_showcase_clips as esc

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "assembly"
            / "trained_modular_plastic_assembly_gru_colab.json"
        )
        fix_path = pol_path.with_name(f"{pol_path.stem}_parity_fixture.json")
        self.assertTrue(pol_path.exists(), f"Missing upgraded assembly GRU: {pol_path}")
        self.assertTrue(fix_path.exists(), f"Missing assembly GRU parity fixture: {fix_path}")

        raw_pol = pol_path.read_text(encoding="utf-8")
        pol = json.loads(raw_pol)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw_pol, pol), [])
        self.assertEqual(pol["schema"], ra.RECURRENT_POLICY_SCHEMA)
        self.assertEqual(int(pol["obs_dim"]), 1531)
        self.assertEqual(int(pol["action_dim"]), 416)
        self.assertEqual(pol["task"], "modular_plastic_assembly")
        self.assertEqual(pol["task_family"], "assembly")
        self.assertEqual(
            pol["policy_quality"],
            "distilled_es_modular_plastic_assembly_gru_colab_m30",
        )
        self.assertEqual(int(pol["branches"]["balance"]["hidden_dim"]), 192)
        self.assertEqual(int(pol["branches"]["manip"]["hidden_dim"]), 192)
        self.assertIn("m30_closed_loop_es", pol.get("training_metadata", {}))
        es_meta = pol["training_metadata"]["m30_closed_loop_es"]
        self.assertEqual(es_meta.get("algorithm"), "frozen_balance_bilateral_svd_ars_es")
        self.assertEqual(int(es_meta.get("rank", -1)), 24)
        self.assertEqual(int(es_meta.get("hidden_rank", -1)), 12)
        self.assertEqual(int(es_meta.get("enc_rank", -1)), 12)
        self.assertTrue(pol["simulation_only"])
        self.assertFalse(pol["physical_operation_authorized"])
        self.assertFalse(pol["manufacturing_release"])
        self.assertFalse(pol["protective_functions_qualified"])
        self.assertFalse(pol["wood_used"])
        self.assertFalse(pol["bioprinted_skin_used"])

        fix = json.loads(fix_path.read_text(encoding="ascii"))
        self.assertEqual(fix["schema"], ra.RECURRENT_PARITY_FIXTURE_SCHEMA)
        self.assertTrue(fix["simulation_only"])
        self.assertFalse(fix["physical_operation_authorized"])
        self.assertLess(float(fix["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)
        self.assertGreaterEqual(len(fix["steps"]), 16)

        # Zero demotions: all 6 M24-M30 promoted recurrent policies + fixtures intact.
        for rel in ALL_PROMOTED_RECURRENT_POLICIES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Promoted policy missing: {rel}")
            f = p.with_name(f"{p.stem}_parity_fixture.json")
            self.assertTrue(f.exists(), f"Parity fixture missing: {f.name}")

        # 13-clip showcase bundle <= 250 KiB including refreshed modular_plastic_assembly_gru.
        sc_path = esc.DEFAULT_SHOWCASE_PATH
        sc_bytes = sc_path.read_bytes()
        sc_text = sc_bytes.decode("ascii")
        sc_bundle = json.loads(sc_text)
        summary = esc.validate_showcase_clips_bundle(
            sc_bundle, raw_bytes=len(sc_bytes), raw_text=sc_text
        )
        self.assertTrue(summary["valid"])
        self.assertGreaterEqual(int(summary["clip_count"]), 13)
        self.assertLessEqual(int(summary["size_bytes"]), esc.MAX_BUNDLE_BYTES)
        self.assertTrue(summary["clips"]["modular_plastic_assembly_gru"]["passed"])


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("numpy") is not None,
    "MuJoCo 4.1.0 and NumPy required for M30 physics tests",
)
class AnthroM30MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 CPU verification of M30 bilateral-SVD ES and assembly GRU."""

    def test_m30_svd_synergy_bilateral_fold_and_checkpoint_parity(self) -> None:
        import numpy as np

        from rl import finetune_recurrent_es as fes, physics_ml_utils as pmu

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "assembly"
            / "trained_modular_plastic_assembly_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))
        sc_list = fes._build_training_scenarios(
            "modular_plastic_assembly", train_seed=30002, num_rand=1, include_canonical=True
        )
        b0 = fes._build_scene_bundle(sc_list[0])
        man_idx = [int(i) for i in pol["branches"]["manip"]["actuator_indices"]]

        # 1. Orthonormal torque-synergy basis (rank=32 captures >= 90% variance).
        basis = pmu.build_manip_torque_synergy_basis(b0["model"], rank=32, man_indices=man_idx)
        u32 = basis["u_torque"]
        self.assertEqual(u32.shape, (126, 32))
        self.assertGreaterEqual(float(basis["explained_variance_ratio"]), 0.90)
        ortho_u = float(np.max(np.abs(u32.T @ u32 - np.eye(32, dtype=np.float32))))
        self.assertLess(ortho_u, 1.0e-5)

        # 2. Orthonormal GRU manifold bases + 504-dim bilateral folding + frozen balance invariance.
        u24 = u32[:, :24]
        mb = fes.build_gru_manifold_bases(pol, b0, hidden_rank=12, enc_rank=12)
        vh, ve = mb["v_h"], mb["v_enc"]
        self.assertEqual(vh.shape, (192, 12))
        self.assertEqual(ve.shape, (192, 12))
        self.assertLess(float(np.max(np.abs(vh.T @ vh - np.eye(12, dtype=np.float32)))), 1.0e-5)
        self.assertLess(float(np.max(np.abs(ve.T @ ve - np.eye(12, dtype=np.float32)))), 1.0e-5)

        layout = fes.compute_es_param_layout(
            rank=24,
            hidden_dim=192,
            enc_dim=192,
            hidden_rank=12,
            enc_rank=12,
        )
        self.assertEqual(int(layout["total_dim"]), 504)
        rng = np.random.default_rng(30)
        theta = rng.normal(0.0, 0.01, size=(504,)).astype(np.float32)
        folded = fes.fold_manip_es_delta_into_policy(
            pol,
            theta,
            u24,
            layout,
            v_h=vh,
            v_enc=ve,
            policy_quality="m30_unit_test_fold",
        )
        self.assertEqual(folded["branches"]["balance"], pol["branches"]["balance"])
        self.assertNotEqual(folded["branches"]["manip"], pol["branches"]["manip"])
        par = ra.verify_recurrent_policy_parity(folded, seq_steps=16, seed=30)
        self.assertTrue(par["passed"])
        self.assertLess(float(par["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

        # 3. Bit-exact state-checkpointed rollout parity (mjSTATE_FULLPHYSICS|WARMSTART|CTRL).
        compiled = ra.compile_recurrent_policy_numpy(pol)
        m_full, ckpt = fes._rollout_scene(b0, compiled, start_step=0, capture_at_step=420)
        self.assertIsNotNone(ckpt)
        m_ckpt, _ = fes._rollout_scene(b0, compiled, start_step=420, ckpt=ckpt)
        self.assertLess(abs(float(m_full["reward"]) - float(m_ckpt["reward"])), 1.0e-12)
        self.assertEqual(bool(m_full["passed"]), bool(m_ckpt["passed"]))

    def test_promoted_m30_assembly_gru_float64_canonical_and_unseen_heldout(self) -> None:
        from rl import distill_assembly_policy as dap, heldout_eval as he

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "assembly"
            / "trained_modular_plastic_assembly_gru_colab.json"
        )
        pol = json.loads(pol_path.read_text(encoding="ascii"))

        par = ra.verify_recurrent_policy_parity(pol, seq_steps=16, seed=30)
        self.assertTrue(par["passed"])
        self.assertLess(float(par["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

        canon = dap.evaluate_assembly_policy(pol, task="modular_plastic_assembly")
        self.assertTrue(canon["passed"], f"Canonical assembly failed: {canon}")
        self.assertEqual(int(canon["passed_count"]), 3)
        for tr in canon["trials"].values():
            self.assertLessEqual(float(tr["peak_tether_tension_n"]), 1.0e-6)
            self.assertLessEqual(float(tr["xy_err_mm"]), 8.0)
            self.assertGreaterEqual(float(tr["upright_cos"]), 0.99)

        ho = he.evaluate_heldout(
            pol, "modular_plastic_assembly", seed=9001, num_trials=12, workers=1
        )
        self.assertGreaterEqual(
            int(ho["passed_count"]),
            9,
            f"M30 assembly GRU regressed below 9/12 on unseen seed=9001: {ho['passed_count']}/12",
        )
        for tr in ho["trials"].values():
            self.assertLessEqual(float(tr["peak_tether_tension_n"]), 1.0e-6)
            self.assertEqual(int(tr["non_rubber_floor_contacts"]), 0)
            self.assertGreaterEqual(float(tr["upright_cos"]), 0.99)


if __name__ == "__main__":
    unittest.main()
