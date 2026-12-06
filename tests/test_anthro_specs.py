"""Unit tests for Anthro-01 M8/M9 covering specs, fleet archetypes, and validator."""

from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from humanoid_robotics.anthro_specs import (
    EXPECTED_ARCHETYPES,
    EXPECTED_COVERINGS,
    audit_anthro_specs,
    validate_archetype_specs,
    validate_covering_specs,
)
from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.strict_json import load_strict
from humanoid_robotics.task import TaskContractError

REPO_ROOT = Path(__file__).resolve().parent.parent
ANTHRO_DIR = REPO_ROOT / "robots" / "anthro-01"
PROFILE_PATH = ANTHRO_DIR / "profile.json"
COVERINGS_PATH = ANTHRO_DIR / "coverings.json"
ARCHETYPES_PATH = ANTHRO_DIR / "archetypes.json"
README_PATH = ANTHRO_DIR / "README.md"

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


class _TestError(ValueError):
    pass


class AnthroSpecsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile, _ = load_strict(PROFILE_PATH, "profile", _TestError)
        cls.coverings, _ = load_strict(COVERINGS_PATH, "coverings", _TestError)
        cls.archetypes, _ = load_strict(ARCHETYPES_PATH, "archetypes", _TestError)

    def test_checked_in_anthro_specs_verify_and_cli_succeeds(self) -> None:
        report = audit_anthro_specs(PROFILE_PATH)
        self.assertEqual(report["schema"], "humanoid-robotics/anthro-specs-audit/1")
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["robot_id"], "anthro-01")
        self.assertEqual(report["covering_count"], 5)
        self.assertEqual(report["archetype_count"], 3)
        self.assertTrue(report["hands_unobscured_across_coverings"])
        self.assertTrue(report["simulation_only"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["manufacturing_release"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main(["audit-anthro-specs", str(PROFILE_PATH)])
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["status"], "verified")

    def test_pure_ascii_and_zero_host_paths_under_robots_anthro_01(self) -> None:
        for path in (PROFILE_PATH, COVERINGS_PATH, ARCHETYPES_PATH, README_PATH):
            raw_bytes = path.read_bytes()
            self.assertTrue(all(b < 128 for b in raw_bytes), f"Non-ASCII byte in {path.name}")
            text = raw_bytes.decode("ascii")
            self.assertIsNone(FORBIDDEN_PATH_RE.search(text), f"Host path leaked in {path.name}")

    def test_covering_specialization_and_vascular_interface_match_m8_m9(self) -> None:
        covs = self.coverings["coverings"]
        self.assertEqual(set(covs.keys()), set(EXPECTED_COVERINGS))
        self.assertEqual(self.coverings["default_covering"], "none")
        self.assertTrue(self.coverings["hands_unobscured"])

        for name, spec in covs.items():
            self.assertTrue(spec["hands_unobscured"], name)
            for key in (
                "wear_mult",
                "maintenance_bonus",
                "fab_bonus",
                "bio_bonus",
                "crop_bonus",
                "animal_bonus",
                "telemetry_bonus",
                "thermal_dissipation_mult",
                "passive_heal_pct_per_h",
                "cost_usd",
                "energy_kwh",
                "heat_delta_c",
                "speed_mult",
                "added_mass_kg",
                "flex_stiffness_ratio",
                "source",
            ):
                self.assertIn(key, spec, f"{name} missing {key}")

        bio = covs["bioprinted_skin"]
        self.assertEqual(bio["specialization_wear_mult"], 0.88)
        self.assertAlmostEqual(bio["passive_heal_pct_per_h"], 1.52)
        vi = bio["vascular_interface"]
        self.assertEqual(vi["arterial_vessels"], 10)
        self.assertEqual(vi["venous_vessels"], 10)
        self.assertTrue(vi["strictly_inside_dermal_envelope"])
        self.assertEqual(vi["anagen_hair"]["default_pigment"], "obsidian_black")
        self.assertEqual(vi["iris_pigment"]["default_pigment"], "cyan_sensor")
        self.assertEqual(
            vi["iris_pigment"]["reversible_pharmacological_credit"],
            "reversible-iris-color-change",
        )

    def test_archetypes_match_three_fleet_configs(self) -> None:
        archs = self.archetypes["archetypes"]
        self.assertEqual(set(archs.keys()), set(EXPECTED_ARCHETYPES))
        self.assertEqual(self.archetypes["default_archetype"], "standard_anthro")
        self.assertEqual(archs["standard_anthro"]["payload_class_kg"], 12.0)
        self.assertEqual(archs["compact_lab"]["payload_class_kg"], 6.0)
        self.assertEqual(archs["heavy_utility"]["payload_class_kg"], 28.0)

    def test_rejects_negative_masses_costs_and_unsafe_coverings(self) -> None:
        bad = copy.deepcopy(self.coverings)
        bad["coverings"]["printed_polymer"]["added_mass_kg"] = -0.5
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

        bad = copy.deepcopy(self.coverings)
        bad["coverings"]["printed_metal"]["cost_usd"] = -1.0
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

        bad = copy.deepcopy(self.coverings)
        bad["coverings"]["printed_polymer"]["hands_unobscured"] = False
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

        bad = copy.deepcopy(self.coverings)
        bad["hands_unobscured"] = False
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

        bad = copy.deepcopy(self.coverings)
        del bad["coverings"]["printed_metal"]
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

        bad = copy.deepcopy(self.coverings)
        bad["coverings"]["bioprinted_skin"]["vascular_interface"]["iris_pigment"]["default_pigment"] = "neon_pink"
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

        bad = copy.deepcopy(self.coverings)
        bad["coverings"]["bioprinted_skin"]["vascular_interface"]["anagen_hair"]["valid_pigments"] = ["obsidian_black"]
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

        bad = copy.deepcopy(self.coverings)
        bad["simulation_only"] = False
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

        bad = copy.deepcopy(self.coverings)
        bad["physical_operation_authorized"] = True
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

        bad = copy.deepcopy(self.coverings)
        bad["manufacturing_release"] = True
        with self.assertRaises(TaskContractError):
            validate_covering_specs(bad)

    def test_rejects_invalid_archetypes_and_nan(self) -> None:
        bad = copy.deepcopy(self.archetypes)
        del bad["archetypes"]["compact_lab"]
        with self.assertRaises(TaskContractError):
            validate_archetype_specs(bad)

        bad = copy.deepcopy(self.archetypes)
        bad["archetypes"]["heavy_utility"]["payload_class_kg"] = float("nan")
        with self.assertRaises(TaskContractError):
            validate_archetype_specs(bad)

        bad = copy.deepcopy(self.archetypes)
        bad["archetypes"]["standard_anthro"]["starter_parts"].pop("gripper")
        with self.assertRaises(TaskContractError):
            validate_archetype_specs(bad)

    def test_audit_anthro_specs_rejects_duplicate_keys_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anthro = root / "robots" / "anthro-01"
            anthro.mkdir(parents=True)
            shutil.copy2(PROFILE_PATH, anthro / "profile.json")
            shutil.copy2(COVERINGS_PATH, anthro / "coverings.json")
            shutil.copy2(ARCHETYPES_PATH, anthro / "archetypes.json")

            # Valid copy passes.
            res = audit_anthro_specs(anthro / "profile.json")
            self.assertEqual(res["status"], "verified")

            # Duplicate key in coverings.json fails.
            (anthro / "coverings.json").write_text(
                '{"schema": "humanoid-robotics/covering-specs/1", "schema": "humanoid-robotics/covering-specs/1"}',
                encoding="ascii",
            )
            with self.assertRaises(TaskContractError):
                audit_anthro_specs(anthro / "profile.json")

            # Path traversal in profile.json fails.
            shutil.copy2(COVERINGS_PATH, anthro / "coverings.json")
            prof = json.loads(PROFILE_PATH.read_text(encoding="ascii"))
            prof["covering_specs_file"] = "../../etc/passwd"
            (anthro / "profile.json").write_text(json.dumps(prof), encoding="ascii")
            with self.assertRaises(TaskContractError):
                audit_anthro_specs(anthro / "profile.json")

            # CLI exits 2 on invalid spec.
            with self.assertRaises(SystemExit) as ctx:
                cli_main(["audit-anthro-specs", str(anthro / "profile.json")])
            self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
