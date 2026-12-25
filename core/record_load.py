"""
core/record_load.py — reuse a record only if it was made by this code from these inputs.

LESSONS.md lessons 2 and 3: a record was trusted by its name or its existence after the code, the
checkpoint or the tokens behind it had changed (six instances, 2026-10-23 to 12-23). The writer has a
refusal (`core/records.write_record`); this is the reader's. Every reuse (a resume, a gate, a read,
a "step already done, skip it") goes through `load_record` and names what the record must have been
made from, **by content digest**:

    want = {"code": fingerprint(__file__, "trackC_writeup/c4_train.py"),
            "inputs.weights_sha256": sha256_file(ckpt / "model.safetensors")}
    rec = load_record(out / "step0.json", expect=want)      # None: not written yet
    if rec is None: ...compute it...

A record that differs, or lacks one of the keys, raises: it is neither silently recomputed (which
mixes two versions in one set) nor silently reused.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Union

PathLike = Union[str, Path]


class RecordStale(RuntimeError):
    """A record on disk was not made by the code or from the inputs the caller has now."""


def sha256_file(path: PathLike, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fingerprint(*paths: PathLike, extra: Any = None) -> str:
    """12 hex characters over the files' bytes, in order, and ``extra`` (the configuration values
    that change what is computed, as JSON). A missing file raises."""
    if not paths:
        raise ValueError("fingerprint of no files")
    h = hashlib.sha256()
    for p in paths:
        h.update(sha256_file(p).encode())
    if extra is not None:
        h.update(json.dumps(extra, sort_keys=True).encode())
    return h.hexdigest()[:12]


_ABSENT = object()


def _get(rec: Any, dotted: str) -> Any:
    for k in dotted.split("."):
        if not isinstance(rec, dict) or k not in rec:
            return _ABSENT
        rec = rec[k]
    return rec


def load_record(path: PathLike, *, expect: Mapping[str, Any]) -> Optional[dict]:
    """The record at ``path`` if every ``expect`` key (dotted) equals the record's; None if there
    is no file; `RecordStale` otherwise. ``expect`` may not be empty: that would check nothing."""
    if not expect:
        raise ValueError("load_record needs at least one expected key (the code's fingerprint)")
    p = Path(path)
    if not p.exists():
        return None
    try:
        rec = json.loads(p.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise RecordStale(f"{p}: not readable JSON ({e})") from e
    for key, want in expect.items():
        got = _get(rec, key)
        if got is _ABSENT:
            raise RecordStale(f"{p}: no '{key}' recorded, so it cannot be shown to match")
        if got != want:
            raise RecordStale(f"{p}: '{key}' is {got!r}, now {want!r}")
    return rec
