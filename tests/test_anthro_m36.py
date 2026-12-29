"""Milestone 36 verification tests: cross-gravity off-world zero-QP floating-base
manipulation (Mars 0.378 g printed_polymer modular_plastic_assembly promoted as
Policy #10, sapling_planting_mars & modular_plastic_assembly_moon fail-closed),
gravity-aware horizons, Gate 1 off-world sweep receipt, centralized 10/10
promoted recurrent policy stdlib parity, MuJoCo Studio Preset #32 with Earth<->Mars
auto-reload & <= 1e-12 SimHistory scrub parity, and 17-clip <= 250 KiB showcase
bundle.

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
import tempfile
import time
import types
from typing import Any
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import neural_obs, recurrent_actor as ra  # noqa: E402
from tools.anthro import (  # noqa: E402
    export_showcase_clips as esc,
    modular_plastic_assembly_qp as mpa,
    offworld_manip_sweep as oms,
    promote_recurrent_policy as prp,
    sapling_planting_qp as spp,
)

FORBIDDEN_HOST_SUBSTRINGS: tuple[str, ...] = (
    "/work" + "space/",
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:" + "\\",
    "D:" + "\\",
)

ALL_10_PROMOTED_RECURRENT_POLICIES: tuple[str, ...] = (
    "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json",
    "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json",
    "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json",
    "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_mars_gru_colab.json",
    "robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json",
)

M36_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "neural_obs.py",
    REPO_ROOT / "rl" / "heldout_eval.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "rl" / "finetune_recurrent_es.py",
    REPO_ROOT / "tools" / "anthro" / "bimanual_tote_qp.py",
    REPO_ROOT / "tools" / "anthro" / "modular_plastic_assembly_qp.py",
    REPO_ROOT / "tools" / "anthro" / "sapling_planting_qp.py",
    REPO_ROOT / "tools" / "anthro" / "offworld_manip_sweep.py",
    REPO_ROOT / "tools" / "anthro" / "promote_recurrent_policy.py",
    REPO_ROOT / "tools" / "anthro" / "export_showcase_clips.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "messages.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "sim_plugin.py",
    REPO_ROOT / "tools" / "anthro" / "studio" / "viewer_plugin.py",
    REPO_ROOT / "experiments" / "offworld_manip_sweep_m36.json",
    REPO_ROOT
    / "robots"
    / "anthro-01"
    / "policies"
    / "assembly"
    / "trained_modular_plastic_assembly_mars_gru_colab.json",
    REPO_ROOT
    / "robots"
    / "anthro-01"
    / "policies"
    / "assembly"
    / "trained_modular_plastic_assembly_mars_gru_colab_parity_fixture.json",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "motion-clips.json",
    REPO_ROOT / "tests" / "test_anthro_m35.py",
    REPO_ROOT / "tests" / "test_anthro_m36.py",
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
            "anthro_studio_messages_m36_stdlib", msg_path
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


class AnthroM36StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 36 verification (zero MuJoCo/NumPy required)."""

    def test_m36_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M36_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M36 file: {path}")
            text = path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".json", ".yml"):
                self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m36_gravity_aware_horizons_profiles_and_seed_guard(self) -> None:
        self.assertEqual(neural_obs.default_modular_assembly_total_steps(gravity_g=1.0), 1093)
        self.assertEqual(neural_obs.default_modular_assembly_total_steps(gravity_g=0.378), 1753)
        self.assertEqual(neural_obs.default_modular_assembly_total_steps(gravity_g=0.165), 1883)
        self.assertEqual(neural_obs.default_sapling_planting_handoff_step(gravity_g=1.0), 1070)
        self.assertEqual(neural_obs.default_sapling_planting_handoff_step(gravity_g=0.378), 1652)
        self.assertEqual(neural_obs.default_sapling_planting_total_steps(gravity_g=1.0), 1650)
        self.assertEqual(neural_obs.default_sapling_planting_total_steps(gravity_g=0.378), 2370)

        self.assertIn("v1", mpa.VALID_MODULAR_TEACHER_PROFILES)
        self.assertIn("offworld_v2", mpa.VALID_MODULAR_TEACHER_PROFILES)
        self.assertEqual(mpa.resolve_modular_teacher_profile("v1"), "v1")
        self.assertEqual(mpa.resolve_modular_teacher_profile("offworld_v2"), "offworld_v2")
        with self.assertRaises(ValueError):
            mpa.resolve_modular_teacher_profile("invalid_profile")

        self.assertIn("v1", spp.VALID_SAPLING_TEACHER_PROFILES)
        self.assertIn("nursery_v2", spp.VALID_SAPLING_TEACHER_PROFILES)
        self.assertIn("nursery_v2_mars", spp.VALID_SAPLING_TEACHER_PROFILES)
        self.assertEqual(
            spp.resolve_sapling_teacher_profile("nursery_v2_mars"), "nursery_v2_mars"
        )

        self.assertEqual(oms.validate_sweep_seeds((36101, 36201)), (36101, 36201))
        for forbidden_seed in (9001, 7777):
            with self.assertRaises(ValueError):
                oms.validate_sweep_seeds((forbidden_seed,))
        with self.assertRaises(ValueError):
            oms.validate_sweep_seeds((36101, 36101))

    def test_m36_gate1_offworld_sweep_receipt_schema_and_fail_closed(self) -> None:
        rec_path = REPO_ROOT / "experiments" / "offworld_manip_sweep_m36.json"
        rec = json.loads(rec_path.read_text(encoding="ascii"))
        self.assertEqual(rec["schema"], oms.OFFWORLD_SWEEP_SCHEMA)
        self.assertTrue(rec["simulation_only"])
        self.assertFalse(rec["physical_operation_authorized"])
        self.assertFalse(rec["manufacturing_release"])
        self.assertFalse(rec["protective_functions_qualified"])
        self.assertFalse(rec["wood_used"])
        self.assertFalse(rec["bioprinted_skin_used"])
        self.assertEqual(rec["seeds"], [36101, 36201])
        self.assertNotIn(9001, rec["seeds"])
        self.assertNotIn(7777, rec["seeds"])

        self.assertEqual(
            rec["gate1_passing_slots"],
            ["modular_plastic_assembly_mars", "sapling_planting_mars"],
        )
        self.assertEqual(rec["gate1_failed_slots"], ["modular_plastic_assembly_moon"])

        mars_mpa = rec["slots"]["modular_plastic_assembly_mars"]
        self.assertTrue(mars_mpa["gate1_passed"])
        self.assertEqual(int(mars_mpa["sweep_passed"]), 46)
        self.assertEqual(int(mars_mpa["sweep_total"]), 48)
        self.assertEqual(int(mars_mpa["canonical_passed"]), 3)
        self.assertTrue(mars_mpa["blocked_rejected"])
        self.assertTrue(mars_mpa["limp_arrested"])
        self.assertAlmostEqual(float(mars_mpa["gravity_g"]), 0.378, places=4)
        self.assertEqual(mars_mpa["covering"], "printed_polymer")
        self.assertEqual(mars_mpa["teacher_profile"], "offworld_v2")

        mars_spp = rec["slots"]["sapling_planting_mars"]
        self.assertTrue(mars_spp["gate1_passed"])
        self.assertEqual(int(mars_spp["sweep_passed"]), 41)
        self.assertEqual(int(mars_spp["sweep_total"]), 48)
        self.assertEqual(int(mars_spp["canonical_passed"]), 3)
        self.assertTrue(mars_spp["blocked_rejected"])
        self.assertTrue(mars_spp["limp_arrested"])
        self.assertEqual(mars_spp["scene_layout"], "ergo_t0_pinch24_well")
        self.assertEqual(mars_spp["teacher_profile"], "nursery_v2_mars")

        moon_mpa = rec["slots"]["modular_plastic_assembly_moon"]
        self.assertFalse(moon_mpa["gate1_passed"])
        self.assertEqual(int(moon_mpa["sweep_passed"]), 4)
        self.assertEqual(int(moon_mpa["sweep_total"]), 48)
        self.assertAlmostEqual(float(moon_mpa["gravity_g"]), 0.165, places=4)

    def test_m36_all_10_promoted_policies_hygiene_and_stdlib_parity(self) -> None:
        self.assertEqual(len(ALL_10_PROMOTED_RECURRENT_POLICIES), 10)
        for rel in ALL_10_PROMOTED_RECURRENT_POLICIES:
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
            if ra.is_hierarchical_recurrent_policy(pol):
                err = ra.verify_hierarchical_recurrent_parity_fixture_stdlib(pol, fix)
            else:
                err = ra.verify_recurrent_parity_fixture_stdlib(pol, fix)
            self.assertLess(err, 1.0e-5, f"Stdlib parity drift on {pol_path.name}: {err}")

        # Honest fail-closed checks on non-promoted off-world slots.
        asm_dir = REPO_ROOT / "robots" / "anthro-01" / "policies" / "assembly"
        self.assertFalse((asm_dir / "trained_modular_plastic_assembly_moon_gru_colab.json").exists())
        self.assertFalse((asm_dir / "trained_sapling_planting_mars_gru_colab.json").exists())

        mars_pol = json.loads(
            (asm_dir / "trained_modular_plastic_assembly_mars_gru_colab.json").read_text(
                encoding="ascii"
            )
        )
        self.assertEqual(mars_pol["task"], "modular_plastic_assembly")
        self.assertEqual(
            mars_pol["policy_quality"],
            "distilled_qp_modular_plastic_assembly_mars_gru_m36",
        )
        tm = mars_pol["training_metadata"]
        self.assertAlmostEqual(float(tm["gravity_g"]), 0.378, places=4)
        self.assertEqual(tm["covering"], "printed_polymer")
        self.assertEqual(tm["modular_teacher_profile"], "offworld_v2")

    def test_m36_studio_preset32_and_17_clip_showcase_bundle(self) -> None:
        msg = _load_studio_messages_stdlib()
        self.assertGreaterEqual(len(msg.WORKBENCH_PRESETS), 32)
        self.assertGreaterEqual(len(msg.NEURAL_TASK_MODES), 10)
        self.assertIn("unwelded_modular_assembly_mars_neural", msg.WORKBENCH_PRESETS)
        self.assertIn("physics_unwelded_modular_assembly_mars_neural", msg.PLAY_MODES)
        self.assertIn("physics_unwelded_modular_assembly_mars_neural", msg.NEURAL_TASK_MODES)
        self.assertIn("physics_unwelded_modular_assembly_mars_neural", msg.ASSEMBLY_MODES)
        spec32 = msg.WORKBENCH_PRESET_SPECS["unwelded_modular_assembly_mars_neural"]
        self.assertAlmostEqual(float(spec32["gravity_g"]), 0.378, places=4)
        self.assertEqual(spec32["physical_covering"], "printed_polymer")
        self.assertEqual(spec32["assembly_scene"], "modular_plastic_assembly")
        self.assertFalse(bool(spec32["assembly_include_pin_stage"]))
        self.assertFalse(bool(spec32["pelvis_weld_stand"]))

        ntc_src = (
            REPO_ROOT / "tools" / "anthro" / "studio" / "neural_task_controller.py"
        ).read_text(encoding="ascii")
        self.assertIn('"modular_plastic_assembly_mars"', ntc_src)
        self.assertIn("trained_modular_plastic_assembly_mars_gru_colab.json", ntc_src)

        self.assertIn("modular_plastic_assembly_mars_gru", esc.REQUIRED_CLIP_IDS)
        self.assertGreaterEqual(len(esc.REQUIRED_CLIP_IDS), 17)
        sc_path = esc.DEFAULT_SHOWCASE_PATH
        sc_bytes = sc_path.read_bytes()
        sc_text = sc_bytes.decode("ascii")
        sc_bundle = json.loads(sc_text)
        summary = esc.validate_showcase_clips_bundle(
            sc_bundle, raw_bytes=len(sc_bytes), raw_text=sc_text
        )
        self.assertTrue(summary["valid"])
        self.assertGreaterEqual(int(summary["clip_count"]), 17)
        self.assertLessEqual(int(summary["size_bytes"]), esc.MAX_BUNDLE_BYTES)
        self.assertTrue(summary["clips"]["modular_plastic_assembly_mars_gru"]["passed"])
        mars_clip = next(
            c
            for c in sc_bundle["clips"]
            if c["clip_id"] == "modular_plastic_assembly_mars_gru"
        )
        self.assertAlmostEqual(float(mars_clip["gravity_g"]), 0.378, places=4)
        self.assertEqual(mars_clip["covering"], "printed_polymer")
        self.assertEqual(mars_clip["venue_tag"], "martian_fab_bay")
        self.assertLessEqual(float(mars_clip["metrics"]["panel_xy_err_mm"]), 8.0)
        self.assertGreaterEqual(float(mars_clip["metrics"]["panel_upright_cos"]), 0.97)
        self.assertLessEqual(float(mars_clip["metrics"]["tether_peak_tension_n"]), 1.0)
        self.assertFalse(bool(mars_clip["metrics"]["wood_used"]))


class AnthroM36PromotionTests(unittest.TestCase):
    """Verify the promotion decision and write boundary without running physics."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.root / "out"
        self.assembly = REPO_ROOT / "robots" / "anthro-01" / "policies" / "assembly"
        self.mars_name = "trained_modular_plastic_assembly_mars_gru_colab.json"
        self.earth_name = "trained_modular_plastic_assembly_gru_colab.json"
        self.canonical = mock.Mock(return_value={"passed": True, "passed_count": 3, "total_trials": 3})
        assembly_eval = types.ModuleType("rl.distill_assembly_policy")
        assembly_eval.evaluate_assembly_policy = self.canonical
        self.enterContext(mock.patch.dict(sys.modules, {assembly_eval.__name__: assembly_eval}))
        self.parity = self.enterContext(mock.patch.object(
            prp.ra, "verify_recurrent_policy_parity",
            return_value={"passed": True, "max_abs_diff_stdlib_vs_numpy": 1e-6},
        ))
        self.enterContext(mock.patch.object(
            prp.ra, "verify_recurrent_parity_fixture_stdlib", return_value=1e-6,
        ))
        self.heldout = self.enterContext(mock.patch.object(prp.he, "evaluate_heldout"))

    def _promote(self, **kwargs: Any) -> dict[str, Any]:
        options = {
            "policy_path": self.assembly / self.mars_name,
            "task": "modular_plastic_assembly",
            "family": "assembly",
            "gravity_g": 0.378,
            "dest_dir": self.dest,
            "workers": 1,
        }
        options.update(kwargs)
        return prp.run_promotion_gate(**options)

    def _scores(self, primary: int, secondary: int, *, secondary_total: int = 12) -> None:
        def heldout(_policy: dict[str, Any], _task: str, *, seed: int, **_kw: Any) -> dict[str, int]:
            if seed == 9001:
                return {"seed": seed, "passed_count": primary, "total_trials": 12}
            self.assertEqual(seed, 7777)
            return {"seed": seed, "passed_count": secondary, "total_trials": secondary_total}

        self.heldout.side_effect = heldout

    def test_offworld_both_heldout_gates_must_pass_before_writing(self) -> None:
        for primary, secondary, total, failure in (
            (8, 12, 12, "heldout_below_gate:8/12<9"),
            (12, 7, 12, "secondary_heldout_below_gate:7/12<8"),
            (12, 8, 11, "offworld_secondary_heldout_incomplete"),
        ):
            with self.subTest(failure=failure):
                self._scores(primary, secondary, secondary_total=total)
                report = self._promote()
                self.assertFalse(report["all_gates_passed"])
                self.assertFalse(report["promoted"])
                self.assertIn(failure, report["failures"])
                self.assertEqual(report["heldout_eval"]["seed"], 9001)
                self.assertEqual(report["secondary_heldout_eval"]["seed"], 7777)
                self.assertEqual(report["written_files"], [])
                self.assertFalse(self.dest.exists())

    def test_offworld_thresholds_and_slot_qualified_output(self) -> None:
        self._scores(9, 8)
        report = self._promote(dry_run=True)
        self.assertTrue(report["all_gates_passed"])
        self.assertFalse(report["promoted"])
        self.assertEqual(report["destination_name"], self.mars_name)
        self.assertEqual(report["written_files"], [])
        self.assertFalse(self.dest.exists())
        canonical_args = self.canonical.call_args.kwargs
        calls = [call.kwargs for call in self.heldout.call_args_list]
        self.assertEqual([call["seed"] for call in calls], [9001, 7777])
        for call in calls:
            self.assertEqual(call["num_trials"], 12)
            self.assertEqual(call["gravity_g"], canonical_args["gravity_g"])
            self.assertEqual(call["covering"], canonical_args["covering"])
        self.assertEqual(canonical_args["gravity_g"], 0.378)
        self.assertEqual(canonical_args["covering"], "printed_polymer")

        self.dest.mkdir()
        earth_dest = self.dest / self.earth_name
        earth_dest.write_text("earth sentinel\n", encoding="ascii")
        report = self._promote()
        self.assertTrue(report["promoted"])
        fixture_name = self.mars_name.removesuffix(".json") + "_parity_fixture.json"
        self.assertEqual(report["written_files"], [self.mars_name, fixture_name])
        self.assertTrue((self.dest / self.mars_name).is_file())
        self.assertTrue((self.dest / fixture_name).is_file())
        self.assertEqual(earth_dest.read_text(encoding="ascii"), "earth sentinel\n")

    def test_offworld_preflight_rejects_weakened_or_mismatched_requests(self) -> None:
        requirements = "offworld_requires_seed_9001_and_at_least_9_of_12"
        for options, failure in (
            ({"heldout_trials": 0}, requirements),
            ({"heldout_seed": 7777}, requirements),
            ({"min_heldout": 8}, requirements),
            ({"gravity_g": 1.0}, "assembly_policy_gravity_mismatch"),
            ({"family": "locomotion"}, "assembly_task_family_mismatch"),
            ({"covering": "elastomer_rubber"}, "offworld_policy_covering_mismatch"),
            ({"dest_name": self.earth_name}, f"offworld_destination_must_be:{self.mars_name}"),
        ):
            with self.subTest(options=options):
                report = self._promote(**options)
                self.assertIn(failure, report["failures"])
                self.assertFalse(report["all_gates_passed"])
                self.assertEqual(report["written_files"], [])
        self.parity.assert_not_called()
        self.canonical.assert_not_called()
        self.heldout.assert_not_called()
        self.assertFalse(self.dest.exists())

    def test_earth_keeps_existing_promotion_defaults(self) -> None:
        self._scores(9, 0)
        report = self._promote(
            policy_path=self.assembly / self.earth_name, gravity_g=1.0, dry_run=True,
        )
        self.assertTrue(report["all_gates_passed"])
        self.assertEqual(report["destination_name"], self.earth_name)
        self.assertIsNone(report["secondary_heldout_eval"])
        self.heldout.assert_called_once()
        self.assertEqual(self.heldout.call_args.kwargs["seed"], 9001)

    def test_mars_sapling_requires_the_registered_planting_layout(self) -> None:
        candidate = json.loads(
            (self.assembly / "trained_sapling_planting_gru_colab.json").read_text(encoding="ascii")
        )
        candidate["training_metadata"].update(
            gravity_g=0.378, covering="printed_polymer", sapling_scene_layout="v1",
        )
        path = self.root / "candidate.json"
        prp.ep.write_json_ascii(path, candidate)
        report = self._promote(policy_path=path, task="sapling_planting", dry_run=True)
        self.assertIn("offworld_policy_scene_layout_must_be:ergo_t0_pinch24_well", report["failures"])
        self.assertFalse(report["all_gates_passed"])
        self.canonical.assert_not_called()
        self.heldout.assert_not_called()


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("numpy") is not None,
    "MuJoCo 4.1.0 and NumPy required for M36 physics tests",
)
class AnthroM36MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 verification of M36 horizons, Mars policy, and Studio Preset #32."""

    def test_m36_horizon_helpers_match_qp_controllers(self) -> None:
        import mujoco

        from tools.anthro import env_covering_suite as ecs, workbench_reach_qp as wqp

        rig = json.loads(
            (REPO_ROOT / "robots" / "anthro-01" / "model" / "rig-manifest.json").read_text(
                encoding="ascii"
            )
        )
        topo = wqp.build_coupling_topology(rig)

        for g, cov, prof in (
            (1.0, "elastomer_rubber", "v1"),
            (0.378, "printed_polymer", "offworld_v2"),
            (0.165, "elastomer_rubber", "offworld_v2"),
        ):
            spec, _ = mpa.build_modular_assembly_scene_spec(
                gravity_g=g,
                covering=cov,
                include_pin_stage=False,
                lod="lod0",
            )
            m = _compile_retry(spec)
            ecs.apply_non_bio_covering_and_gravity(m, covering=cov, gravity_g=g)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            ctrl = mpa.UnweldedModularAssemblyController(
                m,
                topo,
                data_ref=d,
                covering=cov,
                gravity_g=g,
                include_pin_stage=False,
                teacher_profile=prof,
            )
            self.assertEqual(
                int(ctrl.total_steps) + 40,
                neural_obs.default_modular_assembly_total_steps(gravity_g=g),
            )

        spec_s, _ = spp.build_sapling_planting_scene_spec(
            gravity_g=0.378,
            covering="printed_polymer",
            scene_layout="ergo_t0_pinch24_well",
            lod="lod0",
        )
        ms = _compile_retry(spec_s)
        ecs.apply_non_bio_covering_and_gravity(
            ms, covering="printed_polymer", gravity_g=0.378
        )
        ds = mujoco.MjData(ms)
        mujoco.mj_resetDataKeyframe(ms, ds, 0)
        mujoco.mj_forward(ms, ds)
        s_ctrl = spp.UnweldedSaplingPlantingController(
            ms,
            topo,
            data_ref=ds,
            covering="printed_polymer",
            gravity_g=0.378,
            teacher_profile="nursery_v2_mars",
        )
        self.assertEqual(
            int(s_ctrl.s1_total_steps),
            neural_obs.default_sapling_planting_handoff_step(gravity_g=0.378),
        )
        self.assertEqual(
            int(s_ctrl.total_steps) + 30,
            neural_obs.default_sapling_planting_total_steps(gravity_g=0.378),
        )

    def test_m36_studio_preset32_earth_mars_switch_and_scrub_parity(self) -> None:
        if importlib.util.find_spec("mujoco.studio") is None:
            self.skipTest("mujoco.studio required for Studio SimPlugin scrub parity test")

        import mujoco
        from mujoco.studio import sim_history as studio_hist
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

        # 1. Start on Earth Preset #29, then switch to Mars Preset #32 via SetPlayModeEvent.
        plug.on_apply_preset(
            user_messages.ApplyPresetEvent(preset="unwelded_modular_assembly_neural")
        )
        self.assertAlmostEqual(float(plug.gravity_g), 1.0, places=5)
        self.assertEqual(plug.physical_covering, "elastomer_rubber")
        reloads_before = stub.reloads

        plug.on_set_play_mode(
            user_messages.SetPlayModeEvent(
                play_mode="physics_unwelded_modular_assembly_mars_neural"
            )
        )
        self.assertAlmostEqual(float(plug.gravity_g), 0.378, places=5)
        self.assertEqual(plug.physical_covering, "printed_polymer")
        self.assertEqual(plug.play_mode, "physics_unwelded_modular_assembly_mars_neural")
        self.assertGreater(
            stub.reloads,
            reloads_before,
            "Earth -> Mars assembly SetPlayModeEvent must trigger scene reload",
        )

        m, d = _reload_into_stub(plug, stub)
        self.assertAlmostEqual(float(m.opt.gravity[2]), -9.81 * 0.378, places=3)
        self.assertTrue(stub.snaps)
        self.assertEqual(stub.snaps[-1].controller_kind, "neural_gru")

        # 2. Full 1753-step Studio event loop with mid-hold & on-grid scrub parity.
        state_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        state_size = int(mujoco.mj_stateSize(m, state_spec))
        buf_ongrid = np.zeros(state_size, dtype=np.float64)
        buf_midhold = np.zeros(state_size, dtype=np.float64)
        qpos_at_3100: Any = None

        for sub_k in range(1753 * 5):
            if sub_k == 3000:
                mujoco.mj_getState(m, d, buf_ongrid, state_spec)
            if sub_k == 3003:
                mujoco.mj_getState(m, d, buf_midhold, state_spec)
            ev = types.SimpleNamespace(model=m, data=d)
            plug.on_pre_step(ev)
            mujoco.mj_step(m, d)
            plug.on_post_step(ev)
            if sub_k == 3100:
                qpos_at_3100 = d.qpos.copy()

        pbid = int(m.body(mpa.PANEL_BODY_NAME).id)
        ssid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, mpa.JIG_SLOT_SITE))
        ppos = d.body(pbid).xpos
        spos = d.site_xpos[ssid]
        xy_err_mm = 1000.0 * float(
            np.hypot(float(ppos[0] - spos[0]), float(ppos[1] - spos[1]))
        )
        self.assertLessEqual(xy_err_mm, 8.0, f"Studio Mars panel xy_err_mm={xy_err_mm}")
        self.assertGreaterEqual(float(d.body(pbid).xmat[8]), 0.97)
        self.assertLessEqual(float(stub.snaps[-1].assembly_tether_tension_n), 1.0)

        assert qpos_at_3100 is not None
        for label, sub_start, buf in (
            ("mid_hold", 3003, buf_midhold),
            ("on_grid", 3000, buf_ongrid),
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
            for _ in range(sub_start, 3101):
                ev = types.SimpleNamespace(model=m, data=d)
                plug.on_pre_step(ev)
                mujoco.mj_step(m, d)
                plug.on_post_step(ev)
            q_err = float(np.max(np.abs(d.qpos - qpos_at_3100)))
            self.assertLessEqual(
                q_err, 1.0e-12, f"Mars assembly {label} scrub drift: {q_err}"
            )

        # 3. Switch back Mars -> Earth via SetPlayModeEvent and verify auto-reload.
        reloads_back = stub.reloads
        plug.on_set_play_mode(
            user_messages.SetPlayModeEvent(
                play_mode="physics_unwelded_modular_assembly_neural"
            )
        )
        self.assertAlmostEqual(float(plug.gravity_g), 1.0, places=5)
        self.assertEqual(plug.physical_covering, "elastomer_rubber")
        self.assertGreater(stub.reloads, reloads_back)


if __name__ == "__main__":
    unittest.main()
