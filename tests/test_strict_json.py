"""Direct tests for the shared strict-JSON helper.

The audit modules and the course fixture export all delegate decoding to this
helper; these tests pin the decoding rules (duplicate object keys and non-finite
constants fail closed) and that each caller's error type is preserved.
"""

from contextlib import redirect_stderr
import hashlib
import io
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics.cli import main as cli_main
from humanoid_robotics.strict_json import load_strict, loads_strict
from humanoid_robotics.task import TaskContractError, _json as task_json


class StrictJsonTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def _write(self, raw):
        path = self.root / "document.json"
        path.write_bytes(raw)
        return path

    def test_valid_document_returns_value_and_raw_byte_digest(self):
        raw = b'{"alpha": 1, "nested": {"beta": [2, 3]}}'
        document, digest = load_strict(self._write(raw), "document", TaskContractError)
        self.assertEqual(document, {"alpha": 1, "nested": {"beta": [2, 3]}})
        self.assertEqual(digest, hashlib.sha256(raw).hexdigest())

    def test_duplicate_keys_fail_closed_with_the_caller_error_type(self):
        class CallerError(ValueError):
            pass

        with self.assertRaisesRegex(CallerError, "duplicate JSON key: schema"):
            loads_strict(b'{"schema": 1, "schema": 2}', "document", CallerError)
        with self.assertRaisesRegex(TaskContractError, "duplicate JSON key: schema"):
            loads_strict(b'{"schema": 1, "schema": 2}', "document", TaskContractError)

    def test_nested_duplicate_keys_fail_closed(self):
        with self.assertRaisesRegex(TaskContractError, "duplicate JSON key: beta"):
            loads_strict(b'{"alpha": {"beta": 1, "beta": 2}}', "document", TaskContractError)

    def test_non_finite_constants_fail_closed(self):
        for constant in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaisesRegex(TaskContractError, f"invalid JSON constant: {constant}"):
                loads_strict(
                    b'{"value": ' + constant.encode("ascii") + b"}",
                    "document",
                    TaskContractError,
                )

    def test_invalid_json_and_unreadable_paths_use_the_caller_error_type(self):
        with self.assertRaisesRegex(TaskContractError, "document is not valid JSON"):
            loads_strict(b"{not json", "document", TaskContractError)
        missing = self.root / "missing.json"
        with self.assertRaisesRegex(TaskContractError, "cannot read document"):
            load_strict(missing, "document", TaskContractError)

    def test_cli_read_and_task_json_reject_duplicate_keys_and_non_finite_constants(self):
        dup_path = self._write(b'{"schema": "a", "schema": "b"}')
        for argv in (
            ["audit-links", str(dup_path), "--workspace", str(self.root)],
            ["audit-custody", str(dup_path)],
            ["audit-task", str(dup_path), "--workspace", str(self.root)],
        ):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
                cli_main(argv)
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("duplicate JSON key: schema", stderr.getvalue())

        for constant in ("NaN", "Infinity", "-Infinity"):
            bad_path = self._write(
                b'{"value": ' + constant.encode("ascii") + b"}"
            )
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
                cli_main(["audit-custody", str(bad_path)])
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn(f"invalid JSON constant: {constant}", stderr.getvalue())

        with self.assertRaisesRegex(TaskContractError, "duplicate JSON key: id"):
            task_json(b'{"id": "a", "id": "b"}', "robot profile")
        with self.assertRaisesRegex(TaskContractError, "invalid JSON constant: NaN"):
            task_json(b'{"value": NaN}', "robot profile")


if __name__ == "__main__":
    unittest.main()
