"""Shared strict-JSON decoding for the humanoid audits and the fixture export.

Every caller supplies its own error factory, so each keeps its exact error type,
return shape and top-level enforcement; the decoding rules are identical
everywhere: duplicate object keys and non-finite constants (``NaN``,
``Infinity``, ``-Infinity``) fail closed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _pairs(items, error_factory):
    out = {}
    for key, value in items:
        if key in out:
            raise error_factory(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_constant(name, error_factory):
    raise error_factory(f"invalid JSON constant: {name}")


def loads_strict(raw, field, error_factory):
    """Decode JSON bytes, rejecting duplicate keys and non-finite constants."""
    try:
        return json.loads(
            raw,
            object_pairs_hook=lambda items: _pairs(items, error_factory),
            parse_constant=lambda name: _reject_constant(name, error_factory),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as invalid:
        raise error_factory(f"{field} is not valid JSON: {invalid}") from invalid


def load_strict(path, field, error_factory):
    """Read and decode a file, returning ``(document, sha256 hex of the raw bytes)``."""
    try:
        raw = Path(path).read_bytes()
    except OSError as failure:
        raise error_factory(f"cannot read {field}: {failure}") from failure
    return loads_strict(raw, field, error_factory), hashlib.sha256(raw).hexdigest()
