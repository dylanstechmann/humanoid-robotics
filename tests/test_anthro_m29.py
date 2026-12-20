"""Milestone 29 verification tests: branch-split BPTT, opt-in high-clearance
laundry & calibrated pancake teachers (default invariance preserved), upgraded
zero-QP floating-base laundry_handling v2 recurrent GRU (2/2 canonical, 12/12
unseen seed=9001, 12/12 unseen seed=7777, 100% basket deposit, 0.0 N tether),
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
import inspect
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

M29_HYGIENE_FILES: tuple[Path, ...] = (
    REPO_ROOT / "rl" / "recurrent_actor.py",
    REPO_ROOT / "rl" / "distill_domestic_policy.py",
    REPO_ROOT / "rl" / "distill_assembly_policy.py",
    REPO_ROOT / "tools" / "anthro" / "laundry_handling_qp.py",
    REPO_ROOT / "tools" / "anthro" / "pancake_cooking_qp.py",
    REPO_ROOT / "robots" / "anthro-01" / "showcase" / "motion-clips.json",
    REPO_ROOT / "tests" / "test_anthro_m29.py",
)

ALL_PROMOTED_RECURRENT_POLICIES: tuple[str, ...] = (
    "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json",
    "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json",
    "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json",
    "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json",
    "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json",
)


class AnthroM29StdlibTests(unittest.TestCase):
    """Pure-stdlib Milestone 29 tests: branch-split BPTT, opt-in teachers, laundry v2 GRU."""

    def test_m29_files_pure_ascii_and_zero_host_paths(self) -> None:
        for path in M29_HYGIENE_FILES:
            self.assertTrue(path.exists(), f"Missing M29 file: {path}")
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), f"Non-ASCII byte found in {path.name}")
            for bad in FORBIDDEN_HOST_SUBSTRINGS:
                self.assertNotIn(bad, text, f"Forbidden host path {bad!r} in {path.name}")

    def test_m29_branch_split_bptt_and_opt_in_teacher_hooks(self) -> None:
        sig = inspect.signature(ra.DecoupledGRUSequenceTrainer.train_episodes)
        self.assertIn("ep_bal_step_weights", sig.parameters)
        self.assertIn("ep_man_step_weights", sig.parameters)
        self.assertIsNone(sig.parameters["ep_bal_step_weights"].default)
        self.assertIsNone(sig.parameters["ep_man_step_weights"].default)

        dom_src = (REPO_ROOT / "rl" / "distill_domestic_policy.py").read_text(encoding="ascii")
        for token in (
            "--fold-window-weight",
            "ep_man_step_weights=",
            "s0_raise_clear_board",
            "s2_spatula_move_to_drop",
            "s2_spatula_lift_clear",
        ):
            self.assertIn(token, dom_src)

        asm_src = (REPO_ROOT / "rl" / "distill_assembly_policy.py").read_text(encoding="ascii")
        for token in ("--dock-window-weight", "ep_man_step_weights="):
            self.assertIn(token, asm_src)

        lh_src = (REPO_ROOT / "tools" / "anthro" / "laundry_handling_qp.py").read_text(
            encoding="ascii"
        )
        self.assertIn("use_initial_pose_feedback: bool = False", lh_src)

        pc_src = (REPO_ROOT / "tools" / "anthro" / "pancake_cooking_qp.py").read_text(
            encoding="ascii"
        )
        self.assertIn("use_initial_pose_feedback: bool = False", pc_src)

    def test_promoted_m29_laundry_v2_gru_zero_demotions_and_showcase(self) -> None:
        from tools.anthro import export_showcase_clips as esc

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_laundry_handling_gru_colab.json"
        )
        fix_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_laundry_handling_gru_colab_parity_fixture.json"
        )
        self.assertTrue(pol_path.exists(), f"Missing upgraded laundry GRU: {pol_path}")
        self.assertTrue(fix_path.exists(), f"Missing laundry GRU parity fixture: {fix_path}")

        raw_pol = pol_path.read_text(encoding="utf-8")
        pol = json.loads(raw_pol)
        self.assertEqual(prp.validate_policy_hygiene_stdlib(raw_pol, pol), [])
        self.assertEqual(pol["schema"], ra.RECURRENT_POLICY_SCHEMA)
        self.assertEqual(int(pol["obs_dim"]), 1531)
        self.assertEqual(int(pol["action_dim"]), 416)
        self.assertEqual(pol["task"], "laundry_handling")
        self.assertEqual(pol["task_family"], "domestic")
        self.assertEqual(pol["policy_quality"], "distilled_qp_laundry_handling_gru_colab_m29")
        self.assertEqual(int(pol["branches"]["balance"]["hidden_dim"]), 224)
        self.assertEqual(int(pol["branches"]["manip"]["hidden_dim"]), 224)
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

        # Zero demotions: all 6 M24-M29 promoted recurrent policies + fixtures intact.
        for rel in ALL_PROMOTED_RECURRENT_POLICIES:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Promoted policy missing: {rel}")
            f = p.with_name(f"{p.stem}_parity_fixture.json")
            self.assertTrue(f.exists(), f"Parity fixture missing: {f.name}")

        # 13-clip showcase bundle <= 250 KiB including refreshed laundry_handling_gru.
        sc_path = esc.DEFAULT_SHOWCASE_PATH
        sc_bytes = sc_path.read_bytes()
        sc_text = sc_bytes.decode("ascii")
        sc_bundle = json.loads(sc_text)
        sc_sum = esc.validate_showcase_clips_bundle(
            sc_bundle, raw_bytes=len(sc_bytes), raw_text=sc_text
        )
        self.assertTrue(sc_sum["valid"])
        self.assertLessEqual(sc_sum["size_bytes"], esc.MAX_BUNDLE_BYTES)
        self.assertGreaterEqual(sc_sum["clip_count"], 13)
        self.assertIn("laundry_handling_gru", sc_sum["clips"])
        lclip = sc_sum["clips"]["laundry_handling_gru"]
        self.assertTrue(lclip["passed"])
        self.assertEqual(lclip["controller_type"], "neural_decoupled_gru")
        self.assertEqual(lclip["venue_tag"], "habitat_utility")


def _has_mujoco_and_numpy() -> bool:
    return (
        importlib.util.find_spec("mujoco") is not None
        and importlib.util.find_spec("numpy") is not None
    )


@unittest.skipUnless(_has_mujoco_and_numpy(), "mujoco and numpy required")
class AnthroM29MuJoCoTests(unittest.TestCase):
    """MuJoCo 4.1.0 float64 tests for M29 opt-in teachers and upgraded 12/12 laundry v2 GRU."""

    def test_laundry_opt_in_high_clearance_teacher_and_default_invariance(self) -> None:
        import mujoco

        from tools.anthro import (
            laundry_handling_qp as lhq,
            safety_harness_rig as shr,
            workbench_reach_qp as wqp,
        )

        cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
        topo = wqp.build_coupling_topology()

        def _run(use_fb: bool) -> tuple[bool, float, float, float]:
            spec, _ = lhq.build_laundry_handling_scene_spec(
                rig_config=cfg,
                garment_tier="hinged_garment",
                lod="lod0",
                covering="none",
            )
            m = spec.compile()
            shr.apply_safety_rig_runtime(m, cfg)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            mon = shr.SafetyRigMonitor(m, cfg)
            mon.sample_substep(m, d)
            ctrl = lhq.UnweldedLaundryHandlingController(
                m,
                topo,
                data_ref=d,
                garment_tier="hinged_garment",
                use_initial_pose_feedback=use_fb,
            )
            self.assertAlmostEqual(
                sum(float(dur) for _, dur in ctrl._phases), 11.15, places=4
            )
            ctrl.reset(0.05, 0.0)
            pbids = tuple(int(m.body(nm).id) for nm in lhq.GARMENT_PANEL_BODIES)
            cr_id = int(m.body("capitate_r").id)
            wl_sid = int(
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "board_left_lever_site")
            )
            wl0_z = float(d.site_xpos[wl_sid][2])
            init_gm = lhq._measure_garment_geometry(
                m, d, garment_tier="hinged_garment", panel_bids=pbids
            )
            init_area = init_gm["area_m2"]
            min_ar = 1.0
            cur_gm = init_gm
            z_at_105 = -1.0
            for k in range(1120):
                u, _ = ctrl.compute_ctrl(m, d)
                d.ctrl[:416] = u
                for _ in range(5):
                    mujoco.mj_step(m, d)
                    mon.sample_substep(m, d)
                cur_gm = lhq._measure_garment_geometry(
                    m, d, garment_tier="hinged_garment", panel_bids=pbids
                )
                min_ar = min(min_ar, cur_gm["area_m2"] / max(init_area, 1e-6))
                if k == 105:
                    z_at_105 = float(d.body(cr_id).xpos[2]) - wl0_z
            passed = (
                min_ar <= 0.45
                and cur_gm["in_basket_fraction"] >= 0.75
                and mon.tether_peak_tension_n <= 1e-6
            )
            return passed, min_ar, cur_gm["in_basket_fraction"], z_at_105

        pass0, ar0, bask0, z105_0 = _run(False)
        pass1, ar1, bask1, z105_1 = _run(True)
        self.assertTrue(pass0, f"Default fb=False laundry teacher failed: ar={ar0} bask={bask0}")
        self.assertTrue(pass1, f"Opt-in fb=True laundry teacher failed: ar={ar1} bask={bask1}")
        self.assertGreaterEqual(bask0, 0.75)
        self.assertGreaterEqual(bask1, 1.0)
        # Opt-in high-clearance raise clears > +150 mm above board_left_lever_site by k=105.
        self.assertGreaterEqual(z105_1, 0.15)
        self.assertGreater(z105_1, z105_0 + 0.05)

    def test_pancake_opt_in_d3_teacher_and_default_invariance(self) -> None:
        import mujoco

        from tools.anthro import (
            pancake_cooking_qp as pcq,
            safety_harness_rig as shr,
            workbench_reach_qp as wqp,
        )

        cfg = shr.SafetyHarnessConfig(
            enable_tether=True,
            tether_slack_m=0.28,
            enable_racket_anchor=False,
            court_protection=True,
            court_covering="elastomer_rubber",
        )
        topo = wqp.build_coupling_topology()
        trial = pcq.build_default_pancake_trials()[0]  # nominal plate flip

        def _run(use_fb: bool) -> tuple[bool, float, float]:
            spec, _ = pcq.build_pancake_cooking_scene_spec(
                rig_config=cfg,
                pancake_dx_m=trial.pancake_dx_m,
                pancake_dy_m=trial.pancake_dy_m,
                pancake_mass_scale=trial.pancake_mass_scale,
                lod="lod0",
                covering="none",
            )
            m = spec.compile()
            shr.apply_safety_rig_runtime(m, cfg)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            mujoco.mj_forward(m, d)
            mon = shr.SafetyRigMonitor(m, cfg)
            mon.sample_substep(m, d)
            ctrl = pcq.UnweldedPancakeCookingController(
                m,
                topo,
                data_ref=d,
                flip_target="plate",
                use_initial_pose_feedback=use_fb,
            )
            el_q = int(topo.ind_qposadr[topo.name_to_ind["elbow_flexion_r"]])
            drop_el = float(ctrl._keyframes["s2_spatula_move_to_drop"][el_q])
            ctrl.reset(0.05, 0.0)
            pbid = int(m.body(pcq.PANCAKE_BODY_NAME).id)
            px, py = pcq.PLATE_CENTER_XY
            floor_drop = False
            for _ in range(1150):
                u, _ = ctrl.compute_ctrl(m, d)
                d.ctrl[:416] = u
                for _ in range(5):
                    mujoco.mj_step(m, d)
                    mon.sample_substep(m, d)
                    if float(d.body(pbid).xpos[2]) < 0.45:
                        floor_drop = True
            pp = d.body(pbid).xpos
            up_cos = float(d.body(pbid).xmat.reshape(3, 3)[2, 2])
            on_plate = (
                ((float(pp[0]) - px) ** 2 + (float(pp[1]) - py) ** 2) ** 0.5 <= 0.165
                and 0.78 <= float(pp[2]) <= 0.89
            )
            passed = (
                on_plate
                and up_cos < -0.70
                and not floor_drop
                and mon.tether_peak_tension_n <= 1e-6
            )
            return passed, up_cos, drop_el

        pass0, cos0, el0 = _run(False)
        pass1, cos1, el1 = _run(True)
        self.assertTrue(pass0, f"Default fb=False pancake teacher failed: cos={cos0}")
        self.assertTrue(pass1, f"Opt-in fb=True pancake teacher failed: cos={cos1}")
        self.assertLess(cos0, -0.70)
        self.assertLess(cos1, -0.70)
        # Opt-in d3 teacher adds +0.08 rad drop elevation strictly in s2_spatula_move_to_drop.
        self.assertGreater(el1, el0 + 0.05)

    def test_promoted_m29_laundry_v2_gru_canonical_heldout_and_parity(self) -> None:
        from rl import distill_domestic_policy as ddp, heldout_eval as he

        pol_path = (
            REPO_ROOT
            / "robots"
            / "anthro-01"
            / "policies"
            / "domestic"
            / "trained_laundry_handling_gru_colab.json"
        )
        policy = json.loads(pol_path.read_text(encoding="ascii"))
        parity = ra.verify_recurrent_policy_parity(policy, seq_steps=16, seed=29)
        self.assertLess(float(parity["max_abs_diff_stdlib_vs_numpy"]), 1.0e-5)

        ev = ddp.evaluate_domestic_policy_float64(policy, task="laundry_handling")
        self.assertTrue(ev["passed"])
        self.assertEqual(int(ev["passed_count"]), 2)
        self.assertEqual(int(ev["total_trials"]), 2)
        for name, row in ev["trials"].items():
            self.assertTrue(row["passed"], f"Canonical laundry trial failed: {name} -> {row}")
            self.assertAlmostEqual(float(row["end_in_basket_fraction"]), 1.0, places=4)
            self.assertLessEqual(float(row["min_folded_area_ratio"]), 0.25)
            self.assertLessEqual(float(row["tether_peak_tension_n"]), 1e-6)
            self.assertGreaterEqual(float(row["min_pelvis_z_m"]), 0.80)

        # Verify 3 unseen seed=9001 trials that previously failed under M24/S2B (+dy offsets).
        specs = he.heldout_specs("laundry_handling", seed=9001, num_trials=12)
        for idx in (1, 2, 5):
            name, row = he._eval_single_heldout_worker(
                {"policy": policy, "spec": specs[idx]}
            )
            self.assertTrue(row["passed"], f"Heldout laundry trial failed: {name} -> {row}")
            self.assertAlmostEqual(float(row["end_in_basket_fraction"]), 1.0, places=4)
            self.assertLessEqual(float(row["tether_peak_tension_n"]), 1e-6)
            self.assertEqual(int(row["non_rubber_floor_contacts"]), 0)
            self.assertFalse(bool(row["floor_drop"]))


if __name__ == "__main__":
    unittest.main()
