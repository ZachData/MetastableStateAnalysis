"""
core/records.py — write a JSON record only if the values it exists for are populated.

`LESSONS.md` 2: a missing input or dependency makes code write a well-formed but empty, zero or
NaN result that looks like a real one. ROADMAP §5 "Refuse-on-empty writer" asked whether every
runner writes through one writer that refuses that; checked 2026-12-02, none does (200 modules
write JSON or arrays directly, 680 `json.dump` sites; 5 call `core.artifacts.validate_artifact`).
Existing runners are not migrated: editing them moves the code hashes that registered instruments
and records pin. New runners write through `write_record`.

    from core.records import write_record
    write_record(out / "reading.json", body, require=("S.BKup", "pairs.M.per_tau"),
                 allow_constant=("pairs.M.per_tau",))

`require` names dotted key paths. Each must exist and hold at least one number (leaves of nested
lists and dicts are collected; bools count as numbers, strings and None do not). It is refused
if it holds no number, any non-finite number, or (unless listed in `allow_constant`) only one
distinct value; zeros are constant. The counts per path are written into the record as
``"_populated"``, so a reader sees what was checked. Nothing is written on a refusal.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

__all__ = ["RecordRefused", "write_record", "populated"]


class RecordRefused(ValueError):
    """A required value is missing, empty, non-finite or constant."""


def _leaves(x: Any) -> Iterable[float]:
    if isinstance(x, bool):
        yield float(x)
    elif isinstance(x, (int, float)):
        yield float(x)
    elif isinstance(x, Mapping):
        for v in x.values():
            yield from _leaves(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _leaves(v)
    elif hasattr(x, "tolist"):                     # numpy arrays and scalars, without importing numpy
        yield from _leaves(x.tolist())


def _get(obj: Mapping, path: str) -> Any:
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            raise RecordRefused(f"{path!r}: missing ({part!r} not found)")
        cur = cur[part]
    return cur


def populated(obj: Mapping, require: Sequence[str], allow_constant: Sequence[str] = ()) -> dict:
    """The counts per required path; raises RecordRefused on the first path that fails."""
    out = {}
    for path in require:
        vals = list(_leaves(_get(obj, path)))
        n_finite = sum(1 for v in vals if math.isfinite(v))
        n_unique = len({v for v in vals if math.isfinite(v)})
        out[path] = {"n": len(vals), "n_finite": n_finite, "n_unique": n_unique}
        if not vals:
            raise RecordRefused(f"{path!r}: no numbers (empty)")
        if n_finite < len(vals):
            raise RecordRefused(f"{path!r}: {len(vals) - n_finite} of {len(vals)} values are NaN or inf")
        if n_unique == 1 and len(vals) > 1 and path not in allow_constant:
            raise RecordRefused(f"{path!r}: all {len(vals)} values equal {vals[0]!r} (constant); "
                                "list it in allow_constant if that is the answer")
    return out


def write_record(path, obj: Mapping, *, require: Sequence[str],
                 allow_constant: Sequence[str] = (), indent: int = 1) -> Path:
    """Check `require`, add ``_populated``, and write atomically (a temp file, then rename)."""
    if not require:
        raise RecordRefused("write_record needs at least one required path; a record that "
                            "checks nothing is the silent case this exists to stop")
    if "_populated" in obj:
        raise RecordRefused("'_populated' is reserved for the writer's own counts")
    counts = populated(obj, require, allow_constant)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({**obj, "_populated": counts}, indent=indent, allow_nan=False))
    os.replace(tmp, path)
    return path
