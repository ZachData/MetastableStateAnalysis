"""
trackC_writeup/c8_trainlog.py — two guards for the C8′ trainers' append-and-resume protocol, parked as
defects at #476 (CodeRabbit) and carried to the next C8′ trainer (`status-C.md` "C8′ (s1′h) on one
page", Parked): neither was hit by any arm read so far.

1. **A torn last line.** Each trainer appends one JSON line per update to ``train_log.jsonl`` and, on a
   resume, appends a ``segment`` line after whatever the file holds. A crash mid-write leaves a last
   line with no newline; the next segment's line would then be glued to it, and the log would no longer
   parse. ``repair_tail`` truncates the file to its last complete line before any append and returns
   what it dropped, which the trainer records in the segment line.
2. **A resume state that does not name its arm.** ``resume.pt`` carried the code hash but not the arm,
   so a state copied between arm directories would load (`c8ps1f check`'s per-update lr check would
   still refuse the run later). ``check_resume`` refuses a state whose arm or code differs.

The earlier trainers are untouched (their records name their code hashes); new trainers call these.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from trackA_force.a1a import REPO


class TrainLogRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8_trainlog.py").read_bytes()).hexdigest()[:12]


def repair_tail(p: Path) -> dict:
    """Truncate ``p`` to its last complete line if its last line is torn (no trailing newline). A
    complete last line that does not parse is refused, not dropped: no writer here leaves one, so it
    means something other than a crash. Returns ``{"dropped_bytes": n, "dropped": text}``."""
    if not p.exists():
        return {"dropped_bytes": 0, "dropped": ""}
    b = p.read_bytes()
    if b.endswith(b"\n") or not b:
        tail = b.rstrip(b"\n").rsplit(b"\n", 1)[-1]
        if tail.strip():
            try:
                json.loads(tail)
            except ValueError as e:
                raise TrainLogRefused(f"{p}: its last complete line does not parse ({e})") from e
        return {"dropped_bytes": 0, "dropped": ""}
    cut = b.rfind(b"\n") + 1
    with p.open("r+b") as f:
        f.truncate(cut)
    return {"dropped_bytes": len(b) - cut, "dropped": b[cut:].decode("utf-8", "replace")[:200]}


def resume_body(arm: str, code: Mapping, **state) -> dict:
    """The dict a trainer saves as ``resume.pt``: its state plus the arm and code that wrote it (a
    state key ``arm`` or ``code`` is a TypeError: they are set here only)."""
    return {**state, "arm": arm, "code": dict(code)}


def check_resume(r0: Mapping, arm: str, code: Mapping, path: Path = Path("resume.pt")) -> None:
    """Refuse a resume state written for another arm or under other code."""
    if r0.get("arm") != arm:
        raise TrainLogRefused(f"{path}: resume state of arm {r0.get('arm')!r}, not {arm!r}")
    if r0.get("code") != dict(code):
        raise TrainLogRefused(f"{path}: resume state from code {r0.get('code')}, now {dict(code)}")
