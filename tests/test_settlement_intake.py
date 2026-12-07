"""Unit tests for settlement-sim/contribution/1 intake schema and validator."""

from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.settlement_intake import (
    FORBIDDEN_TRUE_FLAGS,
    MAX_CONTRIBUTION_BYTES,
    RAW_SAVE_BLOCK_KEYS,
    RAW_SAVE_TOP_KEYS,
    audit_settlement_run,
    validate_contribution_doc,
)
from humanoid_robotics.strict_json import load_strict
from humanoid_robotics.task import TaskContractError

REPO_ROOT = Path(__file__).resolve().parent.parent
SETTLEMENT_DIR = REPO_ROOT / "experiments" / "settlement_runs"
SCHEMA_PATH = SETTLEMENT_DIR / "schema.contribution-v1.json"
EXAMPLE_PATH = SETTLEMENT_DIR / "example_valid_contribution.json"


class _TestError(ValueError):
    pass


class SettlementIntakeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.example, _ = load_strict(EXAMPLE_PATH, "example_valid_contribution", _TestError)
        cls.schema_doc, _ = load_strict(SCHEMA_PATH, "schema.contribution-v1", _TestError)

    def test_checked_in_directory_and_cli_succeed(self) -> None:
        self.assertEqual(self.schema_doc["properties"]["schema"]["const"], "settlement-sim/contribution/1")
        report = audit_settlement_run(SETTLEMENT_DIR)
        self.assertEqual(report["schema"], "humanoid-robotics/settlement-intake-audit/1")
        self.assertEqual(report["status"], "verified")
        self.assertGreaterEqual(report["checked_count"], 1)
        self.assertTrue(report["simulation_only"])
        self.assertFalse(report["physical_operation_authorized"])
        self.assertFalse(report["manufacturing_release"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main(["audit-settlement-run", str(SETTLEMENT_DIR)])
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["status"], "verified")

    def test_rejects_invalid_and_zero_git_shas(self) -> None:
        for bad_sha in ("0" * 40, "auto", "", "unknown-offline", "abc123", "A" * 40):
            doc = copy.deepcopy(self.example)
            doc["sim_sha"] = bad_sha
            with self.assertRaises(TaskContractError, msg=f"sim_sha={bad_sha!r} should fail"):
                validate_contribution_doc(doc)

            doc = copy.deepcopy(self.example)
            doc["repo_sha"] = bad_sha
            with self.assertRaises(TaskContractError, msg=f"repo_sha={bad_sha!r} should fail"):
                validate_contribution_doc(doc)

    def test_rejects_unsafe_flags_nested_or_top_level(self) -> None:
        for flag, bad_val in (
            ("simulation_only", False),
            ("physical_operation_authorized", True),
            ("manufacturing_release", True),
            ("human_review_required", False),
        ):
            doc = copy.deepcopy(self.example)
            doc[flag] = bad_val
            with self.assertRaises(TaskContractError):
                validate_contribution_doc(doc)

        for nested_flag in (
            "robotActuationAuthorized",
            "robot_actuation_authorized",
            "clinicalOrSurgicalRelease",
            "biologicalMaterialPresent",
            "human_intervention_authorized",
            "physical_operation_authorized",
            "manufacturing_release",
        ):
            doc = copy.deepcopy(self.example)
            doc["metrics"]["nested"] = {nested_flag: True}
            with self.assertRaises(TaskContractError):
                validate_contribution_doc(doc)

    def test_rejects_raw_save_payloads(self) -> None:
        raw_save = copy.deepcopy(self.example)
        raw_save["schema"] = "living-settlement-sim/save/7"
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(raw_save)

        raw_blocks = copy.deepcopy(self.example)
        raw_blocks["economy"] = {"credits": 100}
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(raw_blocks)

    def test_rejects_duplicate_keys_nan_proto_pollution_nul_and_host_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Duplicate JSON key
            dup_path = root / "dup.json"
            dup_raw = EXAMPLE_PATH.read_text(encoding="utf-8").replace(
                '"simulation_only": true',
                '"simulation_only": true, "simulation_only": true',
            )
            dup_path.write_text(dup_raw, encoding="utf-8")
            with self.assertRaises(TaskContractError):
                audit_settlement_run(dup_path)

            # NaN JSON constant
            nan_path = root / "nan.json"
            nan_raw = EXAMPLE_PATH.read_text(encoding="utf-8").replace(
                '"run_count": 1',
                '"run_count": NaN',
            )
            nan_path.write_text(nan_raw, encoding="utf-8")
            with self.assertRaises(TaskContractError):
                audit_settlement_run(nan_path)

            # Prototype-pollution key (case-insensitive)
            for proto_key in (
                "__proto__",
                "__PROTO__",
                "constructor",
                "CONSTRUCTOR",
                "prototype",
                "PROTOTYPE",
            ):
                doc = copy.deepcopy(self.example)
                doc["metrics"][proto_key] = {"x": 1}
                with self.assertRaises(TaskContractError, msg=f"key={proto_key!r} should fail"):
                    validate_contribution_doc(doc)

            # Host path token
            for host_tok in ("/work" + "space/foo", "/ho" + "me/user/bar", "/Us" + "ers/dev/x", "C" + ":\\temp\\x"):
                doc = copy.deepcopy(self.example)
                doc["notes"] = f"origin: {host_tok}"
                with self.assertRaises(TaskContractError):
                    validate_contribution_doc(doc)

            # NUL byte
            nul_path = root / "nul.json"
            nul_path.write_bytes(EXAMPLE_PATH.read_bytes() + b"\x00")
            with self.assertRaises(TaskContractError):
                audit_settlement_run(nul_path)

            # Oversized (> 1 MiB)
            big = copy.deepcopy(self.example)
            big["metrics"]["padding"] = "a" * (MAX_CONTRIBUTION_BYTES + 100)
            raw_big = json.dumps(big).encode("utf-8")
            with self.assertRaises(TaskContractError):
                validate_contribution_doc(big, raw_bytes=raw_big)

    def test_rejects_bad_timestamps_notes_and_benchmark_enums(self) -> None:
        doc = copy.deepcopy(self.example)
        doc["created_at"] = "2026-13-01T00:00:00Z"
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(doc)

        doc = copy.deepcopy(self.example)
        doc["notes"] = "line1\nline2"
        validate_contribution_doc(doc)

        doc = copy.deepcopy(self.example)
        doc["notes"] = "bad\x07bell"
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(doc)

        for c1_char in ("\u0080", "\u0085", "\u009f"):
            doc = copy.deepcopy(self.example)
            doc["notes"] = f"hello{c1_char}world"
            with self.assertRaises(TaskContractError, msg=f"notes with {c1_char!r} should fail"):
                validate_contribution_doc(doc)

            doc = copy.deepcopy(self.example)
            doc["metrics"]["tag"] = f"val{c1_char}x"
            with self.assertRaises(TaskContractError, msg=f"string value with {c1_char!r} should fail"):
                validate_contribution_doc(doc)

            doc = copy.deepcopy(self.example)
            doc["metrics"][f"key{c1_char}x"] = 1
            with self.assertRaises(TaskContractError, msg=f"dict key with {c1_char!r} should fail"):
                validate_contribution_doc(doc)

        doc = copy.deepcopy(self.example)
        doc["metrics"]["runs"][0]["covering"] = "titanium_armor"
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(doc)

        doc = copy.deepcopy(self.example)
        doc["metrics"]["runs"][0]["benchmark_id"] = "unknown_bench"
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(doc)

        doc = copy.deepcopy(self.example)
        doc["metrics"]["runs"][0]["archetype"] = "mega_mech"
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(doc)

    def test_rejects_dotdot_and_windows_reserved_contribution_ids(self) -> None:
        for bad_id in (
            "contrib..evil",
            "a..b",
            "CON",
            "con.run",
            "PRN",
            "AUX",
            "NUL",
            "COM1",
            "com9.v1",
            "LPT1",
            "lpt9.json",
        ):
            doc = copy.deepcopy(self.example)
            doc["contribution_id"] = bad_id
            with self.assertRaises(TaskContractError, msg=f"contribution_id={bad_id!r} should fail"):
                validate_contribution_doc(doc)

    def test_directory_handling_empty_and_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(TaskContractError):
                audit_settlement_run(root, allow_empty_dir=False)

            empty_res = audit_settlement_run(root, allow_empty_dir=True)
            self.assertEqual(empty_res["status"], "verified_empty")
            self.assertEqual(empty_res["checked_count"], 0)

            (root / "a.json").write_bytes(EXAMPLE_PATH.read_bytes())
            (root / "b.json").write_bytes(EXAMPLE_PATH.read_bytes())
            with self.assertRaises(TaskContractError):
                audit_settlement_run(root)

            # CLI exits 2 on invalid dir
            with self.assertRaises(SystemExit) as ctx:
                cli_main(["audit-settlement-run", str(root)])
            self.assertEqual(ctx.exception.code, 2)

    def test_m13_full_union_parity_flags_raw_save_robots_controls_and_reserved_ids(self) -> None:
        # Exact union counts matching living-settlement-sim/hub/worktrees.py + commit 27a5288.
        self.assertEqual(len(FORBIDDEN_TRUE_FLAGS), 34)
        self.assertEqual(len(RAW_SAVE_BLOCK_KEYS), 19)
        self.assertEqual(RAW_SAVE_TOP_KEYS, RAW_SAVE_BLOCK_KEYS | {"robots"})

        # Every single forbidden true flag must fail closed when nested as boolean True.
        for flag in sorted(FORBIDDEN_TRUE_FLAGS):
            doc = copy.deepcopy(self.example)
            doc["metrics"]["nested_flags"] = {flag: True}
            with self.assertRaises(TaskContractError, msg=f"flag {flag!r}=True should fail"):
                validate_contribution_doc(doc)

        # Every single raw-save block key must fail closed both top-level and nested.
        for block_key in sorted(RAW_SAVE_BLOCK_KEYS):
            top_doc = copy.deepcopy(self.example)
            top_doc[block_key] = {}
            with self.assertRaises(TaskContractError, msg=f"top-level {block_key!r} should fail"):
                validate_contribution_doc(top_doc)

            nested_doc = copy.deepcopy(self.example)
            nested_doc["metrics"]["nested"] = {block_key: []}
            with self.assertRaises(TaskContractError, msg=f"nested {block_key!r} should fail"):
                validate_contribution_doc(nested_doc)

        # Top-level "robots" (any type) and nested "robots" dict must fail closed.
        top_robots = copy.deepcopy(self.example)
        top_robots["robots"] = 3
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(top_robots)

        nested_robots_dict = copy.deepcopy(self.example)
        nested_robots_dict["metrics"]["robots"] = {"anthro_1": {"hp": 100}}
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(nested_robots_dict)

        # Nested raw living-settlement-sim/save/* schema must fail closed.
        nested_save_schema = copy.deepcopy(self.example)
        nested_save_schema["metrics"]["embedded"] = {"schema": "living-settlement-sim/save/7"}
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(nested_save_schema)

        # Strict control-char rejection: newline allowed ONLY in $.notes.
        for bad_val in ("bad\x07bell", "line1\nline2", "tab\there", "del\x7fchar", "cr\rchar"):
            ctrl_doc = copy.deepcopy(self.example)
            ctrl_doc["metrics"]["label"] = bad_val
            with self.assertRaises(TaskContractError, msg=f"metrics value {bad_val!r} should fail"):
                validate_contribution_doc(ctrl_doc)

        key_nl_doc = copy.deepcopy(self.example)
        key_nl_doc["metrics"]["bad\nkey"] = 1
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(key_nl_doc)

        non_str_key_doc = copy.deepcopy(self.example)
        non_str_key_doc["metrics"][123] = "bad"
        with self.assertRaises(TaskContractError):
            validate_contribution_doc(non_str_key_doc)

        # Reserved and prototype-pollution contribution_id stems must fail closed.
        for bad_id in (
            "schema",
            "schema.contribution-v1",
            "schema_v1",
            "example_valid_contribution",
            "readme",
            "readme.md",
            "constructor",
            "CONSTRUCTOR",
            "prototype",
            "PROTOTYPE",
            "__proto__",
        ):
            bad_doc = copy.deepcopy(self.example)
            bad_doc["contribution_id"] = bad_id
            with self.assertRaises(TaskContractError, msg=f"contribution_id={bad_id!r} should fail"):
                validate_contribution_doc(bad_doc)


if __name__ == "__main__":
    unittest.main()
