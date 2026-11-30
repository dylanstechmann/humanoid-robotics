import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics import TaskContractError, audit_sweep
from humanoid_robotics.cli import main as cli_main


PAYLOADS = (2.0, 4.0)
REACHES = (0.4, 0.6)
REFERENCE = {"payload_kg": 4.0, "reach_m": 0.6}
VARIANT_SPECS = (
    ("manual_fixture", "manual_fixture", 15.0, 0.0, (0.1, 0.05, 0.0, 0.0)),
    ("stationary_arm", "fixed_arm", 20.0, 0.4, (0.08, 0.1, 0.25, 0.1)),
    ("pocket_pal_humanoid", "humanoid", 30.0, 1.0, (0.05, 0.2, 0.2, 0.15)),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _symbolic_cell(baseline_minutes, baseline_energy, gains, payload_kg, reach_m):
    duration_gain_mass, duration_gain_reach, energy_gain_mass, energy_gain_reach = gains
    payload_ratio = payload_kg / REFERENCE["payload_kg"]
    reach_ratio = reach_m / REFERENCE["reach_m"]
    duration_factor = 1.0 + duration_gain_mass * (payload_ratio - 1.0) + duration_gain_reach * (reach_ratio - 1.0)
    energy_factor = 1.0 + energy_gain_mass * (payload_ratio - 1.0) + energy_gain_reach * (reach_ratio - 1.0)
    return (round(baseline_minutes * duration_factor, 6), round(baseline_energy * energy_factor, 6))


def make_report(fixture_pins):
    variants = []
    cells = []
    for variant_id, morphology, baseline_minutes, baseline_energy, gains in VARIANT_SPECS:
        variant_cells = []
        for payload_kg in PAYLOADS:
            for reach_m in REACHES:
                duration, energy = _symbolic_cell(baseline_minutes, baseline_energy, gains,
                                                  payload_kg, reach_m)
                cell = {
                    "variant_id": variant_id,
                    "payload_kg": payload_kg,
                    "reach_m": reach_m,
                    "symbolic_duration_minutes": duration,
                    "symbolic_energy_kwh": energy,
                }
                variant_cells.append(cell)
                cells.append(cell)
        durations = [cell["symbolic_duration_minutes"] for cell in variant_cells]
        energies = [cell["symbolic_energy_kwh"] for cell in variant_cells]
        variants.append({
            "variant_id": variant_id,
            "morphology": morphology,
            "baseline_duration_minutes": baseline_minutes,
            "baseline_energy_kwh": baseline_energy,
            "duration_mass_gain": gains[0],
            "duration_reach_gain": gains[1],
            "energy_mass_gain": gains[2],
            "energy_reach_gain": gains[3],
            "cell_count": len(variant_cells),
            "symbolic_duration_minutes": {"min": min(durations), "max": max(durations)},
            "symbolic_energy_kwh": {"min": min(energies), "max": max(energies)},
        })
    return {
        "schema": "pocket-pal-inert-transfer-sweep/1",
        "concept_only": True,
        "symbolic_model_only": True,
        "checked_poses": 0,
        "physics_validated": False,
        "measured_capability": False,
        "manufacturing_release": False,
        "physical_operation_authorized": False,
        "evidence": "synthetic symbolic bookkeeping only",
        "shared_task_id": "inert-carrier-variant-comparison",
        "grid": {
            "payload_kg": list(PAYLOADS),
            "reach_m": list(REACHES),
            "grid_cells": len(PAYLOADS) * len(REACHES),
        },
        "variant_count": len(variants),
        "row_count": len(cells),
        "symbolic_model": {"reference": dict(REFERENCE)},
        "variants": variants,
        "cells": cells,
        "source_pins": fixture_pins,
    }


class SweepAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name)
        cad_examples = self.workspace / "machine-cad-agent/examples"
        cad_examples.mkdir(parents=True)
        sweep_fixture = cad_examples / "inert-transfer-sweep.json"
        variant_fixture = cad_examples / "variant-comparison-inert-transfer.json"
        sweep_fixture.write_text('{"fixture": "sweep"}\n', encoding="utf-8")
        variant_fixture.write_text('{"fixture": "variant"}\n', encoding="utf-8")
        self.fixture_pins = {
            "sweep_fixture": {
                "artifact": "examples/inert-transfer-sweep.json",
                "sha256": digest(sweep_fixture),
                "bytes": sweep_fixture.stat().st_size,
            },
            "variant_comparison_fixture": {
                "artifact": "examples/variant-comparison-inert-transfer.json",
                "sha256": digest(variant_fixture),
                "bytes": variant_fixture.stat().st_size,
            },
        }
        self.report = make_report(self.fixture_pins)
        report_dir = self.workspace / "humanoid-robotics/examples"
        report_dir.mkdir(parents=True)
        self.report_path = report_dir / "inert-transfer-sweep-report.json"
        self.report_path.write_text(json.dumps(self.report), encoding="utf-8")
        self.contract = {
            "schema": "humanoid-robotics/sweep-audit-contract/1",
            "sweep_id": "pocket-pal-inert-transfer-sweep",
            "scope": "simulation_only",
            "evidence": {
                "inert_transfer_sweep": {
                    "project": "humanoid-robotics",
                    "artifact": "examples/inert-transfer-sweep-report.json",
                    "sha256": digest(self.report_path),
                }
            },
        }

    def _write_report(self):
        self.report_path.write_text(json.dumps(self.report), encoding="utf-8")
        self.contract["evidence"]["inert_transfer_sweep"]["sha256"] = digest(self.report_path)

    def test_valid_sweep_passes_symbolic_checks(self):
        report = audit_sweep(self.contract, self.workspace)
        self.assertEqual(report["schema"], "humanoid-robotics/sweep-audit/1")
        self.assertEqual(report["status"], "eligible_for_symbolic_comparison")
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["variant_count"], 3)
        self.assertEqual(report["row_count"], 12)
        self.assertTrue(all(v["arithmetic_verified"] for v in report["variants"]))
        self.assertTrue(all(pin["verified"] for pin in report["source_pins"].values()))
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["physical_operation_authorized"])

    def test_min_max_arithmetic_tamper_fails_closed(self):
        self.report["variants"][1]["symbolic_duration_minutes"]["min"] += 1.0
        self._write_report()
        report = audit_sweep(self.contract, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("sweep_report:variants[1]:duration_min_max_mismatch", report["blockers"])

    def test_checked_poses_and_flags_fail_closed(self):
        self.report["checked_poses"] = 1
        self._write_report()
        report = audit_sweep(self.contract, self.workspace)
        self.assertIn("sweep_report:checked_poses_nonzero", report["blockers"])

        self.report = make_report(self.fixture_pins)
        self.report["symbolic_model_only"] = False
        self.report["manufacturing_release"] = True
        self._write_report()
        report = audit_sweep(self.contract, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("sweep_report:symbolic_model_only_must_be_true", report["blockers"])
        self.assertIn("sweep_report:manufacturing_release_must_be_false", report["blockers"])
        self.assertIn("forbidden_true_flag:$.manufacturing_release", report["blockers"])
        self.assertFalse(report["manufacturing_release"])

    def test_row_count_and_grid_consistency_fail_closed(self):
        self.report["row_count"] = 11
        self._write_report()
        report = audit_sweep(self.contract, self.workspace)
        self.assertIn("sweep_report:row_count_mismatch", report["blockers"])

        self.report = make_report(self.fixture_pins)
        self.report["grid"]["grid_cells"] = 5
        self.report["row_count"] = 15
        self.report["cells"] = self.report["cells"][:15]
        self._write_report()
        report = audit_sweep(self.contract, self.workspace)
        self.assertIn("sweep_report:grid_cell_count_mismatch", report["blockers"])
        self.assertIn("sweep_report:rows_vs_grid_mismatch", report["blockers"])

    def test_fixture_pin_mismatch_blocks_after_cad_edit(self):
        (self.workspace / "machine-cad-agent/examples/inert-transfer-sweep.json").write_text(
            '{"fixture": "edited"}\n', encoding="utf-8"
        )
        report = audit_sweep(self.contract, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("sweep_report:source_pin_digest_mismatch:sweep_fixture", report["blockers"])

    def test_contract_pin_mismatch_blocks_before_parsing(self):
        self.contract["evidence"]["inert_transfer_sweep"]["sha256"] = "0" * 64
        report = audit_sweep(self.contract, self.workspace)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("evidence:inert_transfer_sweep:digest_mismatch", report["blockers"])
        self.assertEqual(report["variants"], [])

    def test_schema_and_scope_errors_raise(self):
        bad = copy.deepcopy(self.contract)
        bad["schema"] = "unknown/1"
        with self.assertRaisesRegex(TaskContractError, "schema must be"):
            audit_sweep(bad, self.workspace)
        bad = copy.deepcopy(self.contract)
        bad["scope"] = "physical"
        with self.assertRaisesRegex(TaskContractError, "simulation_only"):
            audit_sweep(bad, self.workspace)

    def test_cli_exit_codes_and_determinism(self):
        contract_path = self.workspace / "sweep-check.json"
        contract_path.write_text(json.dumps(self.contract), encoding="utf-8")
        first = io.StringIO()
        with redirect_stdout(first):
            cli_main(["audit-sweep", str(contract_path), "--workspace", str(self.workspace)])
        second = io.StringIO()
        with redirect_stdout(second):
            cli_main(["audit-sweep", str(contract_path), "--workspace", str(self.workspace)])
        self.assertEqual(first.getvalue(), second.getvalue())
        self.assertEqual(json.loads(first.getvalue())["status"], "eligible_for_symbolic_comparison")

        self.report["checked_poses"] = 2
        self._write_report()
        contract_path.write_text(json.dumps(self.contract), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-sweep", str(contract_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 1)

        bad = copy.deepcopy(self.contract)
        bad["schema"] = "unknown/1"
        bad_path = self.workspace / "bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["audit-sweep", str(bad_path), "--workspace", str(self.workspace)])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
