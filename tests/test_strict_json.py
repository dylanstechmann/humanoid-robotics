"""Direct tests for the shared strict-JSON helper.

The audit modules and the course fixture export all delegate decoding to this
helper; these tests pin the decoding rules (duplicate object keys and non-finite
constants fail closed) and that each caller's error type is preserved.
"""

import hashlib
from pathlib import Path
import tempfile
import unittest

from humanoid_robotics.strict_json import load_strict, loads_strict
from humanoid_robotics.task import TaskContractError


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


if __name__ == "__main__":
    unittest.main()
