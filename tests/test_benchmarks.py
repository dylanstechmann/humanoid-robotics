"""Unit and integration tests for Anthro-01 MuJoCo benchmark harnesses.

Stdlib tests verify lazy ``mujoco``/``numpy`` imports, ``sys.path`` setup,
parameter validation, CLI contracts, pure ASCII, and zero host paths.
Runtime MuJoCo 4.1.0 tests run automatically whenever ``mujoco`` and ``numpy``
are importable.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import BENCHMARK_IDS  # noqa: E402
from benchmarks import common as bench_common  # noqa: E402
from benchmarks import dexterous_manipulation  # noqa: E402
from benchmarks import locomotion_benchmark  # noqa: E402
from benchmarks import run_all  # noqa: E402
from benchmarks import thermal_wear_stress  # noqa: E402
from benchmarks import vascular_skin_flex  # noqa: E402
from humanoid_robotics.anthro_specs import FORBIDDEN_HOST_PATH_RE  # noqa: E402
from humanoid_robotics.settlement_intake import (  # noqa: E402
    CONTRIBUTION_SCHEMA,
    RAW_SAVE_TOP_KEYS,
    audit_settlement_run,
    validate_contribution_doc,
)
from humanoid_robotics.strict_json import load_strict  # noqa: E402

try:
    import mujoco  # type: ignore[import-not-found]  # noqa: F401
    import numpy  # type: ignore[import-not-found]  # noqa: F401

    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False

HARNESS_MODULES = (
    locomotion_benchmark,
    dexterous_manipulation,
    thermal_wear_stress,
    vascular_skin_flex,
)


class _StrictError(ValueError):
    pass


class BenchmarkStdlibTests(unittest.TestCase):
    def test_pure_ascii_and_zero_host_paths(self) -> None:
        bench_dir = REPO_ROOT / "benchmarks"
        files = sorted(bench_dir.glob("*.py")) + [Path(__file__).resolve()]
        self.assertGreaterEqual(len(files), 8)
        for path in files:
            raw = path.read_bytes()
            self.assertTrue(all(b < 128 for b in raw), f"Non-ASCII byte in {path.name}")
            text = raw.decode("ascii")
            match = FORBIDDEN_HOST_PATH_RE.search(text)
            self.assertIsNone(match, f"Forbidden host path in {path.name}: {match}")

    def test_lazy_imports_without_mujoco_or_numpy(self) -> None:
        # Spawn isolated subprocess blocking mujoco and numpy imports to guarantee
        # stdlib-only unittest discovery works even when neither package is installed.
        probe = "\n".join(
            [
                "import importlib, sys",
                "class _Blocker:",
                "    def find_spec(self, fullname, path=None, target=None):",
                "        if fullname in ('mujoco', 'numpy') or fullname.startswith(('mujoco.', 'numpy.')):",
                "            raise ModuleNotFoundError(f'blocked {fullname}')",
                "        return None",
                "sys.meta_path.insert(0, _Blocker())",
                "for mod_name in (",
                "    'benchmarks',",
                "    'benchmarks.common',",
                "    'benchmarks.locomotion_benchmark',",
                "    'benchmarks.dexterous_manipulation',",
                "    'benchmarks.thermal_wear_stress',",
                "    'benchmarks.vascular_skin_flex',",
                "    'benchmarks.run_all',",
                "):",
                "    importlib.import_module(mod_name)",
                "assert 'mujoco' not in sys.modules",
                "assert 'numpy' not in sys.modules",
                "assert str(importlib.import_module('benchmarks').SRC_DIR) in sys.path",
                "assert str(importlib.import_module('benchmarks').REPO_ROOT) in sys.path",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Lazy import probe failed\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )

    def test_invalid_covering_archetype_and_params_rejected(self) -> None:
        for mod in HARNESS_MODULES:
            with self.assertRaises(ValueError):
                mod.run_benchmark(covering="titanium_foil")
            with self.assertRaises(ValueError):
                mod.run_benchmark(archetype="quadruped_proto")
            with self.assertRaises(ValueError):
                mod.run_benchmark(seed=-1)
            with self.assertRaises(ValueError):
                mod.run_benchmark(steps=0)
            with self.assertRaises(ValueError):
                mod.run_benchmark(gravity_g=-0.5)
            with self.assertRaises(ValueError):
                mod.run_benchmark(gravity_g=float("nan"))

        with self.assertRaises(ValueError):
            run_all.run_all_benchmarks(covering="unknown_shell")
        with self.assertRaises(ValueError):
            run_all.run_all_benchmarks(archetype="unknown_arch")

        # CLI argument parser rejects invalid covering/archetype cleanly.
        for mod in (*HARNESS_MODULES, run_all):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    mod.main(["--covering", "invalid_cov"])
                self.assertEqual(ctx.exception.code, 2)

                with self.assertRaises(SystemExit) as ctx2:
                    mod.main(["--archetype", "invalid_arch"])
                self.assertEqual(ctx2.exception.code, 2)

                with self.assertRaises(SystemExit) as help_ctx:
                    with contextlib.redirect_stdout(io.StringIO()):
                        mod.main(["--help"])
                self.assertEqual(help_ctx.exception.code, 0)

        # Runtime value errors inside CLI exit with code 2.
        with contextlib.redirect_stderr(io.StringIO()):
            rc = locomotion_benchmark.main(["--steps", "0"])
        self.assertEqual(rc, 2)
        with contextlib.redirect_stderr(io.StringIO()):
            rc2 = run_all.main(["--seed", "-3"])
        self.assertEqual(rc2, 2)

    def test_benchmark_ids_and_defaults_consistent(self) -> None:
        self.assertEqual(
            BENCHMARK_IDS,
            (
                "locomotion_benchmark",
                "dexterous_manipulation",
                "thermal_wear_stress",
                "vascular_skin_flex",
            ),
        )
        self.assertEqual(
            tuple(m.BENCHMARK_ID for m in HARNESS_MODULES),
            BENCHMARK_IDS,
        )
        self.assertEqual(bench_common.FRAME_SKIP, 5)

    def test_selection_list_parsing_and_fail_closed_export_cli(self) -> None:
        self.assertEqual(
            run_all.parse_selection_list("all", bench_common.EXPECTED_COVERINGS, "coverings"),
            bench_common.EXPECTED_COVERINGS,
        )
        self.assertEqual(
            run_all.parse_selection_list(
                "none, bioprinted_skin, none",
                bench_common.EXPECTED_COVERINGS,
                "coverings",
            ),
            ("none", "bioprinted_skin"),
        )
        for bad_sel in ("", " , ", "none,titanium_armor", "unknown"):
            with self.assertRaises(ValueError):
                run_all.parse_selection_list(bad_sel, bench_common.EXPECTED_COVERINGS, "coverings")

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "contrib.json"
            valid_sha = "a" * 40
            # Missing --sim-sha (and no --discover-sim-sha) fails closed exit 2 before MuJoCo.
            with contextlib.redirect_stderr(io.StringIO()):
                rc_missing = run_all.main(
                    ["--steps", "5", "--export-contribution", str(out_path)]
                )
            self.assertEqual(rc_missing, 2)
            self.assertFalse(out_path.exists())

            # Zero SHA fails closed exit 2.
            with contextlib.redirect_stderr(io.StringIO()):
                rc_zero = run_all.main(
                    [
                        "--steps",
                        "5",
                        "--sim-sha",
                        "0" * 40,
                        "--repo-sha",
                        valid_sha,
                        "--export-contribution",
                        str(out_path),
                    ]
                )
            self.assertEqual(rc_zero, 2)
            self.assertFalse(out_path.exists())

            # Reserved contribution_id fails closed exit 2.
            with contextlib.redirect_stderr(io.StringIO()):
                rc_reserved = run_all.main(
                    [
                        "--steps",
                        "5",
                        "--sim-sha",
                        valid_sha,
                        "--repo-sha",
                        valid_sha,
                        "--contribution-id",
                        "schema.v1",
                        "--export-contribution",
                        str(out_path),
                    ]
                )
            self.assertEqual(rc_reserved, 2)
            self.assertFalse(out_path.exists())

            # Invalid --coverings fails closed exit 2.
            with contextlib.redirect_stderr(io.StringIO()):
                rc_bad_cov = run_all.main(["--coverings", "none,bad_shell", "--steps", "5"])
            self.assertEqual(rc_bad_cov, 2)

            # Non-repo subdirectory inside a git repo must fail closed (no parent walk-up).
            with self.assertRaises(ValueError):
                run_all.resolve_git_head_sha(REPO_ROOT / "docs", "sim_sha")

            # --discover-sim-sha when sibling living-settlement-sim is absent fails closed exit 2.
            isolated_repo = Path(tmp) / "isolated_repo"
            isolated_repo.mkdir()
            orig_root = run_all.REPO_ROOT
            try:
                run_all.REPO_ROOT = isolated_repo
                with contextlib.redirect_stderr(io.StringIO()):
                    rc_no_sibling = run_all.main(
                        [
                            "--steps",
                            "5",
                            "--discover-sim-sha",
                            "--repo-sha",
                            valid_sha,
                            "--export-contribution",
                            str(out_path),
                        ]
                    )
                self.assertEqual(rc_no_sibling, 2)
                self.assertFalse(out_path.exists())
            finally:
                run_all.REPO_ROOT = orig_root

            # --export-contribution pointing to an existing directory fails closed exit 2 before MuJoCo.
            with contextlib.redirect_stderr(io.StringIO()):
                rc_dir = run_all.main(
                    [
                        "--steps",
                        "5",
                        "--sim-sha",
                        valid_sha,
                        "--repo-sha",
                        valid_sha,
                        "--export-contribution",
                        tmp,
                    ]
                )
            self.assertEqual(rc_dir, 2)

            # Disallowed control chars (\r, \t) or host path in --notes fail closed exit 2.
            for bad_note in ("line1\r\nline2", "tab\there", "origin /work" + "space/x"):
                with contextlib.redirect_stderr(io.StringIO()):
                    rc_bad_note = run_all.main(
                        [
                            "--steps",
                            "5",
                            "--sim-sha",
                            valid_sha,
                            "--repo-sha",
                            valid_sha,
                            "--notes",
                            bad_note,
                            "--export-contribution",
                            str(out_path),
                        ]
                    )
                self.assertEqual(rc_bad_note, 2, f"bad note {bad_note!r} should fail")
                self.assertFalse(out_path.exists())

    def test_build_contribution_bundle_stdlib_single_and_matrix(self) -> None:
        fake_suite = {
            "schema": bench_common.SUITE_SCHEMA,
            "seed": 42,
            "covering": "none",
            "archetype": "standard_anthro",
            "gravity_g": 1.0,
            "steps": 10,
            "frame_skip": 5,
            "physics_xml_sha256": "b" * 64,
            "mujoco_version": "4.1.0",
            "simulation_only": True,
            "physical_operation_authorized": False,
            "passed": True,
            "benchmark_count": 1,
            "benchmarks": {
                "locomotion_benchmark": {
                    "benchmark_id": "locomotion_benchmark",
                    "covering": "none",
                    "archetype": "standard_anthro",
                    "gravity_g": 1.0,
                    "steps": 10,
                    "passed": True,
                    "metrics": {"nan_free": True, "stride_mps": 0.45, "cost_of_transport": 0.5},
                }
            },
        }
        single_bundle = run_all.build_contribution_bundle(
            fake_suite,
            sim_sha="1" * 40,
            repo_sha="2" * 40,
            created_at="2026-12-07T00:00:00Z",
        )
        validate_contribution_doc(single_bundle)
        self.assertEqual(single_bundle["schema"], CONTRIBUTION_SCHEMA)
        self.assertEqual(single_bundle["direction"], "benchmark_run")
        self.assertEqual(single_bundle["metrics"]["covering"], "none")
        self.assertEqual(single_bundle["metrics"]["archetype"], "standard_anthro")
        self.assertNotIn("benchmark_id", single_bundle["metrics"])

        suite2 = json.loads(json.dumps(fake_suite))
        suite2["covering"] = "printed_metal"
        suite2["benchmarks"]["locomotion_benchmark"]["covering"] = "printed_metal"
        fake_matrix = {
            "schema": bench_common.MATRIX_SCHEMA,
            "seed": 42,
            "coverings": ["none", "printed_metal"],
            "archetypes": ["standard_anthro"],
            "gravity_g": 1.0,
            "steps": 10,
            "frame_skip": 5,
            "physics_xml_sha256": "b" * 64,
            "mujoco_version": "4.1.0",
            "simulation_only": True,
            "physical_operation_authorized": False,
            "passed": True,
            "suite_count": 2,
            "benchmark_count": 2,
            "suites": [fake_suite, suite2],
        }
        multi_bundle = run_all.build_contribution_bundle(
            fake_matrix,
            sim_sha="1" * 40,
            repo_sha="2" * 40,
            author_handle="ext-contributor-01",
            author_mode="external_contributor",
            notes="Line 1: covering trade sweep.\nLine 2: simulation only.",
            created_at="2026-12-07T00:00:00Z",
        )
        validate_contribution_doc(multi_bundle)
        self.assertEqual(multi_bundle["direction"], "covering_trade")
        self.assertEqual(multi_bundle["author"]["mode"], "external_contributor")
        self.assertIn("\n", multi_bundle["notes"])
        self.assertNotIn("covering", multi_bundle["metrics"])
        self.assertNotIn("benchmark_id", multi_bundle["metrics"])
        self.assertEqual(multi_bundle["metrics"]["archetype"], "standard_anthro")
        self.assertEqual(multi_bundle["metrics"]["run_count"], 2)
        for blocked in RAW_SAVE_TOP_KEYS:
            self.assertNotIn(blocked, multi_bundle)
            self.assertNotIn(blocked, multi_bundle["metrics"])


@unittest.skipUnless(HAS_MUJOCO, "mujoco not installed")
class BenchmarkMuJoCoTests(unittest.TestCase):
    def _assert_result_contract(
        self,
        res: dict,
        *,
        expected_id: str,
        covering: str,
        archetype: str,
        gravity_g: float,
        steps: int,
    ) -> None:
        self.assertEqual(res["schema"], bench_common.RESULT_SCHEMA)
        self.assertEqual(res["benchmark_id"], expected_id)
        self.assertEqual(res["covering"], covering)
        self.assertEqual(res["archetype"], archetype)
        self.assertAlmostEqual(res["gravity_g"], gravity_g)
        self.assertEqual(res["steps"], steps)
        self.assertEqual(res["frame_skip"], 5)
        self.assertTrue(res["simulation_only"])
        self.assertFalse(res["physical_operation_authorized"])
        self.assertTrue(res["passed"], f"{expected_id} failed: {res}")
        self.assertTrue(res["metrics"]["nan_free"])
        self.assertEqual(
            res["physics_xml_sha256"],
            bench_common.compute_physics_xml_sha256(),
        )
        for key, val in res["metrics"].items():
            if isinstance(val, float):
                self.assertTrue(math.isfinite(val), f"{expected_id}.{key} not finite")

    def test_default_suite_passes_and_is_bit_identical_deterministic(self) -> None:
        suite_a = run_all.run_all_benchmarks(
            seed=42,
            covering="none",
            archetype="standard_anthro",
            gravity_g=1.0,
            steps=100,
        )
        suite_b = run_all.run_all_benchmarks(
            seed=42,
            covering="none",
            archetype="standard_anthro",
            gravity_g=1.0,
            steps=100,
        )

        self.assertEqual(suite_a["schema"], bench_common.SUITE_SCHEMA)
        self.assertTrue(suite_a["simulation_only"])
        self.assertFalse(suite_a["physical_operation_authorized"])
        self.assertTrue(suite_a["passed"])
        self.assertEqual(suite_a["benchmark_count"], 4)
        self.assertEqual(
            json.dumps(suite_a, sort_keys=True),
            json.dumps(suite_b, sort_keys=True),
        )

        for bid in BENCHMARK_IDS:
            self._assert_result_contract(
                suite_a["benchmarks"][bid],
                expected_id=bid,
                covering="none",
                archetype="standard_anthro",
                gravity_g=1.0,
                steps=100,
            )
            self.assertEqual(
                suite_a["benchmarks"][bid]["metrics"],
                suite_b["benchmarks"][bid]["metrics"],
            )
            self.assertEqual(
                suite_a["benchmarks"][bid]["passed"],
                suite_b["benchmarks"][bid]["passed"],
            )

        # Verify individual harness determinism and specific threshold invariants.
        loc = suite_a["benchmarks"]["locomotion_benchmark"]["metrics"]
        self.assertEqual(loc["steps_completed"], 100)
        self.assertGreater(loc["com_stability_m"], 0.35)
        self.assertGreater(loc["stride_mps"], 0.0)

        dex = suite_a["benchmarks"]["dexterous_manipulation"]["metrics"]
        self.assertGreater(dex["finger_rom_rad"], 0.25)
        self.assertGreaterEqual(dex["grip_stability_pct"], 60.0)
        self.assertTrue(dex["hands_unobscured"])

        thm = suite_a["benchmarks"]["thermal_wear_stress"]["metrics"]
        self.assertLess(thm["peak_actuator_temp_c"], 125.0)
        self.assertGreaterEqual(thm["delta_wear_pct"], 0.0)
        self.assertAlmostEqual(
            thm["thermal_margin_c"],
            round(90.0 - thm["peak_actuator_temp_c"], 4),
            places=3,
        )

        vas = suite_a["benchmarks"]["vascular_skin_flex"]["metrics"]
        self.assertFalse(vas["wearing_bioprinted_skin"])
        self.assertEqual(vas["perfusion_retention_pct"], 0.0)

    def test_all_coverings_and_archetypes_pass_all_harnesses(self) -> None:
        for cov in ("none", "bioprinted_skin", "printed_polymer", "printed_metal", "legacy_printed_shell"):
            suite = run_all.run_all_benchmarks(
                seed=42,
                covering=cov,
                archetype="standard_anthro",
                gravity_g=1.0,
                steps=25,
            )
            self.assertTrue(suite["passed"], f"Suite failed for covering={cov}")
            for bid in BENCHMARK_IDS:
                self._assert_result_contract(
                    suite["benchmarks"][bid],
                    expected_id=bid,
                    covering=cov,
                    archetype="standard_anthro",
                    gravity_g=1.0,
                    steps=25,
                )
            dex_m = suite["benchmarks"]["dexterous_manipulation"]["metrics"]
            self.assertTrue(dex_m["hands_unobscured"], cov)

            vas_m = suite["benchmarks"]["vascular_skin_flex"]["metrics"]
            if cov == "bioprinted_skin":
                self.assertTrue(vas_m["wearing_bioprinted_skin"])
                self.assertGreaterEqual(vas_m["perfusion_retention_pct"], 50.0)
                self.assertLessEqual(vas_m["dermal_strain_pct"], 45.0)
                self.assertGreater(vas_m["follicle_retention_pct"], 50.0)
            else:
                self.assertFalse(vas_m["wearing_bioprinted_skin"])
                self.assertEqual(vas_m["perfusion_retention_pct"], 0.0)

        for arch in ("standard_anthro", "compact_lab", "heavy_utility"):
            suite = run_all.run_all_benchmarks(
                seed=7,
                covering="bioprinted_skin",
                archetype=arch,
                gravity_g=1.0,
                steps=25,
            )
            self.assertTrue(suite["passed"], f"Suite failed for archetype={arch}")
            for bid in BENCHMARK_IDS:
                self._assert_result_contract(
                    suite["benchmarks"][bid],
                    expected_id=bid,
                    covering="bioprinted_skin",
                    archetype=arch,
                    gravity_g=1.0,
                    steps=25,
                )

    def test_physics_sensitivity_across_coverings_and_gravity(self) -> None:
        none_res = run_all.run_all_benchmarks(
            seed=42, covering="none", archetype="standard_anthro", gravity_g=1.0, steps=40
        )
        metal_res = run_all.run_all_benchmarks(
            seed=42, covering="printed_metal", archetype="standard_anthro", gravity_g=1.0, steps=40
        )
        # Printed metal adds 7.4 kg -> higher COT in locomotion, lower wear_mult -> lower wear.
        self.assertGreater(
            metal_res["benchmarks"]["locomotion_benchmark"]["metrics"]["cost_of_transport"],
            none_res["benchmarks"]["locomotion_benchmark"]["metrics"]["cost_of_transport"],
        )
        self.assertLess(
            metal_res["benchmarks"]["thermal_wear_stress"]["metrics"]["delta_wear_pct"],
            none_res["benchmarks"]["thermal_wear_stress"]["metrics"]["delta_wear_pct"],
        )

        low_g = locomotion_benchmark.run_benchmark(
            seed=42, covering="none", archetype="standard_anthro", gravity_g=0.38, steps=30
        )
        high_g = locomotion_benchmark.run_benchmark(
            seed=42, covering="none", archetype="standard_anthro", gravity_g=1.2, steps=30
        )
        self.assertTrue(low_g["passed"])
        self.assertTrue(high_g["passed"])
        self.assertNotEqual(low_g["metrics"], high_g["metrics"])

    def test_cli_out_writes_strict_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_suite = Path(tmp) / "suite.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = run_all.main(
                    [
                        "--seed",
                        "42",
                        "--covering",
                        "bioprinted_skin",
                        "--archetype",
                        "compact_lab",
                        "--steps",
                        "15",
                        "--out",
                        str(out_suite),
                    ]
                )
            self.assertEqual(rc, 0)
            loaded, _ = load_strict(out_suite, "suite.json", _StrictError)
            self.assertEqual(loaded["schema"], bench_common.SUITE_SCHEMA)
            self.assertTrue(loaded["passed"])
            self.assertEqual(loaded["covering"], "bioprinted_skin")
            self.assertEqual(loaded["archetype"], "compact_lab")

            out_single = Path(tmp) / "loc.json"
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = locomotion_benchmark.main(
                    ["--seed", "42", "--steps", "15", "--out", str(out_single)]
                )
            self.assertEqual(rc2, 0)
            loaded_single, _ = load_strict(out_single, "loc.json", _StrictError)
            self.assertEqual(loaded_single["schema"], bench_common.RESULT_SCHEMA)
            self.assertEqual(loaded_single["benchmark_id"], "locomotion_benchmark")

    def test_cli_multi_covering_export_contribution_passes_settlement_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_contrib = Path(tmp) / "m13_contrib.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = run_all.main(
                    [
                        "--coverings",
                        "none,bioprinted_skin",
                        "--archetypes",
                        "standard_anthro,compact_lab",
                        "--seed",
                        "42",
                        "--steps",
                        "15",
                        "--sim-sha",
                        "bbb4c88000000000000000000000000000000001",
                        "--repo-sha",
                        "a4055a2000000000000000000000000000000001",
                        "--created-at",
                        "2026-12-07T00:00:00Z",
                        "--export-contribution",
                        str(out_contrib),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_contrib.is_file())
            audit = audit_settlement_run(out_contrib)
            self.assertEqual(audit["status"], "verified")
            self.assertEqual(audit["checked_count"], 1)
            self.assertEqual(audit["contributions"][0]["direction"], "covering_trade")

            bundle, _ = load_strict(out_contrib, "m13_contrib.json", _StrictError)
            self.assertEqual(bundle["schema"], CONTRIBUTION_SCHEMA)
            self.assertEqual(bundle["metrics"]["run_count"], 16)
            self.assertNotIn("covering", bundle["metrics"])
            self.assertNotIn("archetype", bundle["metrics"])
            self.assertNotIn("benchmark_id", bundle["metrics"])
            self.assertTrue(bundle["simulation_only"])
            self.assertFalse(bundle["physical_operation_authorized"])
            self.assertFalse(bundle["manufacturing_release"])
            self.assertTrue(bundle["human_review_required"])


if __name__ == "__main__":
    unittest.main()
