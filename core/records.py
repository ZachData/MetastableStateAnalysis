"""
core/records.py — write a JSON record only if the values it exists for are populated.

`LESSONS.md` 2: a missing input or dependency makes code write a well-formed but empty, zero or
NaN result that looks like a real one. ROADMAP §5 "Refuse-on-empty writer" asked whether every
runner writes through one writer that refuses that; checked 2026-12-02, none does:

    git ls-files '*.py' | grep -v '^tests/\\|^archive/\\|^tools/' | xargs grep -l 'json\\.dump'
    # 193 modules; and 1 module outside core/artifacts.py calls validate_artifact(

That command counts any `json.dump` text, printing included. `tools/lint_repo.py` rule 11 counts
file writes (`json.dump(`, `write_text(json.dumps(`, `.write(json.dumps(`) outside `scripts/` and
`data/` too; its frozen list, `tools/json_writers_allowlist.cfg`, is the count that governs.
Existing runners are not migrated where editing them moves the code hashes that registered
instruments and records pin (most of the list, not all; its header). **New runners write through
`write_record`** (STATE "Map"); a write that is not a record (a JSONL log, a marker) carries
`# json-writer: <reason>` on its line.

    from core.records import write_record
    write_record(out / "reading.json", body,
                 require=("S.BKup",),                       # one statistic, all its values pooled
                 require_each=(("pairs", "M", "per_tau"),), # each child checked on its own
                 allow_constant={"S.BKL": "BKL is 0 on most items by design"})

A path is a dotted string or a tuple of keys (for keys that contain dots, such as τ "0.0001").
Each required path must exist and hold at least `min_n` numbers (leaves of nested lists, dicts and
numpy values; bools count). It is refused if any leaf is `None` (a missing value, counted), any
number is NaN or inf, or (unless `allow_constant` names it, with a reason) all its numbers are one
value and there are at least two; zeros are constant. `require_each` applies the same test to each
immediate child of the path, so one dead child cannot hide inside a pooled parent (`/challenge-pr`
on #416, finding 2). A NaN or inf outside the required paths is refused too, naming its path.
The counts and the reasons are written into the record as ``"_populated"``. Nothing is written
on a refusal.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Tuple, Union

__all__ = ["RecordRefused", "write_record", "populated"]

PathLike = Union[str, Tuple[str, ...]]


class RecordRefused(ValueError):
    """A required value is missing, empty, non-finite or constant."""


def _plain(x: Any) -> Any:
    """numpy arrays and scalars (and torch tensors) to Python, without importing numpy: every one
    has `.tolist()`. (A `.item()` fallback was dead for all of them and removed, `/challenge-pr` on
    #436; an object with neither is left as is, and json refuses it, so nothing is written.)"""
    if hasattr(x, "tolist") and not isinstance(x, (str, bytes)):
        return x.tolist()
    return x


def _json_default(x: Any) -> Any:
    """json's fallback: `.tolist()`, or a TypeError that names the type (returning `x` unchanged
    made json report a misleading 'Circular reference detected')."""
    if hasattr(x, "tolist") and not isinstance(x, (str, bytes)):
        return x.tolist()
    raise TypeError(f"{type(x).__name__} is not JSON serializable and has no .tolist()")


def _leaves(x: Any) -> Iterable[Any]:
    """Numbers (ints kept exact, floats as is), missing values as None; strings are skipped."""
    x = _plain(x)
    if x is None:
        yield None
    elif isinstance(x, bool):
        yield int(x)
    elif isinstance(x, int):
        yield x                                     # exact: floats merge ints past 2**53
    elif isinstance(x, float):
        yield x
    elif isinstance(x, Mapping):
        for v in x.values():
            yield from _leaves(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _leaves(v)


def _keys(path: PathLike) -> Tuple[str, ...]:
    return tuple(path.split(".")) if isinstance(path, str) else tuple(path)


def _name(path: PathLike) -> str:
    return path if isinstance(path, str) else "/".join(path)


def _get(obj: Mapping, path: PathLike) -> Any:
    cur: Any = obj
    for part in _keys(path):
        if not isinstance(cur, Mapping) or part not in cur:
            raise RecordRefused(f"{_name(path)!r}: missing ({part!r} not found)")
        cur = cur[part]
    return cur


def _check(name: str, value: Any, min_n: int, constant_ok: bool) -> dict:
    vals = list(_leaves(value))
    nums = [v for v in vals if v is not None]
    n_missing = len(vals) - len(nums)
    # An int is finite; math.isfinite(10**400) raises OverflowError (#436, finding 6).
    finite = [v for v in nums if isinstance(v, int) or math.isfinite(v)]
    counts = {"n": len(nums), "n_missing": n_missing, "n_finite": len(finite),
              "n_unique": len(set(finite))}
    if n_missing:
        raise RecordRefused(f"{name!r}: {n_missing} of {len(vals)} values are missing (None)")
    if len(nums) < min_n:
        raise RecordRefused(f"{name!r}: {len(nums)} numbers, fewer than min_n = {min_n}"
                            + (" (empty)" if not nums else ""))
    if len(finite) < len(nums):
        raise RecordRefused(f"{name!r}: {len(nums) - len(finite)} of {len(nums)} values are NaN or inf")
    if len(set(finite)) == 1 and len(nums) > 1 and not constant_ok:
        raise RecordRefused(f"{name!r}: all {len(nums)} values equal {nums[0]!r} (constant); "
                            "name it in allow_constant, with a reason, if that is the answer")
    return counts


def populated(obj: Mapping, require: Sequence[PathLike] = (), *,
              require_each: Sequence[PathLike] = (), min_n: int = 1,
              allow_constant: Mapping[str, str] = None) -> dict:
    """The counts per required path (and per child for `require_each`); raises RecordRefused
    on the first failure. `allow_constant` maps a path name to the reason it may be constant."""
    allow = dict(allow_constant or {})
    out = {}
    for path in require:
        name = _name(path)
        out[name] = _check(name, _get(obj, path), min_n, name in allow)
    for path in require_each:
        node = _plain(_get(obj, path))
        if not isinstance(node, Mapping) or not node:
            raise RecordRefused(f"{_name(path)!r}: require_each needs a non-empty mapping")
        for k, v in node.items():
            name = _name(tuple(_keys(path)) + (str(k),))
            out[name] = _check(name, v, min_n, name in allow or _name(path) in allow)
    if not out:
        raise RecordRefused("nothing required; a record that checks nothing is the silent case "
                            "this exists to stop")
    for name, reason in allow.items():
        if name in out:
            out[name]["constant_allowed"] = reason
    return out


def _nonfinite_path(x: Any, at: Union[str, None] = None) -> Union[str, None]:
    """The first non-finite float's path; `at` is None only at the root, so a top-level key ""
    is named '' and not '<root>' (`/challenge-pr` on #436, finding 2)."""
    x = _plain(x)
    if isinstance(x, float) and not math.isfinite(x):
        return "<root>" if at is None else at
    if isinstance(x, Mapping):
        for k, v in x.items():
            p = _nonfinite_path(v, str(k) if at is None else f"{at}/{k}")
            if p is not None:
                return p
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            p = _nonfinite_path(v, f"{at or ''}[{i}]")
            if p is not None:
                return p
    return None


def write_record(path, obj: Mapping, *, require: Sequence[PathLike] = (),
                 require_each: Sequence[PathLike] = (), min_n: int = 1,
                 allow_constant: Mapping[str, str] = None, indent: int = 1) -> Path:
    """Check, add ``_populated``, and write atomically (a temp file, then rename)."""
    if "_populated" in obj:
        raise RecordRefused("'_populated' is reserved for the writer's own counts")
    counts = populated(obj, require, require_each=require_each, min_n=min_n,
                       allow_constant=allow_constant)
    bad = _nonfinite_path(obj)
    if bad is not None:
        raise RecordRefused(f"{bad!r}: NaN or inf outside the required paths; JSON cannot hold "
                            "it, and writing None instead would hide it: fix the value or require it")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(name)                                # unique per call: concurrent writers do not share it
    os.chmod(tmp, 0o644)                            # mkstemp makes 0600; records are shared reads
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps({**obj, "_populated": counts}, indent=indent, allow_nan=False,
                               default=_json_default))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path
