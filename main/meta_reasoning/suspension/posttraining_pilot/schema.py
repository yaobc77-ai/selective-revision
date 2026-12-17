"""Small, closed JSON contracts shared by the offline and GPU entry points."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from . import PROTOCOL_ID

TRAIN_MECHANISMS = tuple(f"T{i}" for i in range(1, 7))
EVAL_MECHANISMS = tuple(f"E{i}" for i in range(1, 7))
MECHANISMS = TRAIN_MECHANISMS + EVAL_MECHANISMS
PROFILES = ("F", "L", "X", "M")
ORIGINS = ("reference", "legal_wrong", "base_generated")
SYSTEMS = ("B", "S", "C", "D", "C+PG", "D+PG")
STATUSES = ("pass", "fail", "unknown", "invalidated")


class ContractError(ValueError):
    """A structural or protocol error, distinct from a model's failed answer."""


def strict_keys(value: Any, required: set[str], optional: set[str] = frozenset(), *, name="object"):
    if type(value) is not dict:
        raise ContractError(f"{name} must be an object")
    missing = required - value.keys()
    unknown = value.keys() - required - optional
    if missing or unknown:
        raise ContractError(f"{name}: missing={sorted(missing)}, unknown={sorted(unknown)}")


def integer(value: Any, low: int | None = None, high: int | None = None, *, name="integer"):
    if type(value) is not int or (low is not None and value < low) or (high is not None and value > high):
        raise ContractError(f"invalid {name}")
    return value


def identifier(value: Any, *, name="id"):
    if type(value) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ContractError(f"invalid {name}")
    return value


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ContractError(f"non-finite JSON constant: {value}")


def loads(text: str):
    return json.loads(text, object_pairs_hook=_object, parse_constant=_constant)


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def clone(value):
    return loads(canonical(value))


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_digest(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path: str | Path):
    return loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path: str | Path):
    result = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            raise ContractError(f"blank JSONL record at line {number}")
        result.append(loads(line))
    return result


def write_json(path: str | Path, value: Any, *, overwrite=False):
    """Atomic local artifact write; replacing a protocol artifact is opt-in."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if not overwrite:
        # Exclusive creation also protects a competing run from overwriting a freeze.
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        return
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_jsonl(path: str | Path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")


def aggregate(statuses) -> str:
    """Integrity > known failure > unresolved > all pass; empty is unresolved."""
    statuses = list(statuses)
    if any(s not in STATUSES for s in statuses):
        raise ContractError("unknown assessment status")
    if "invalidated" in statuses:
        return "invalidated"
    if "fail" in statuses:
        return "fail"
    if not statuses or "unknown" in statuses:
        return "unknown"
    return "pass"


def assessment(status: str, code: str | None = None, **details):
    if status not in STATUSES:
        raise ContractError("unknown assessment status")
    return {"status": status, "code": code, **details}


def finite_number(value, *, name="number", minimum=None):
    if type(value) not in (int, float) or not math.isfinite(value) or (minimum is not None and value < minimum):
        raise ContractError(f"invalid {name}")
    return float(value)
