"""
core/train_guard.py — a refused training run stays refused, and a reader reads only what a clean
segment finished.

The hole (CodeRabbit on #409, parked at C8′ (m) U1b, carried at (m)'s close to ROADMAP §8 C8′'s
harness list): nine trainers (`c8pm_train`, `c8p`, `c8ph`, `c8pj`, `c8_train`, `c8_causal`,
`c4pdf_bk`, `c4pdf_train`, `c4pc_train`) save `resume.pt` at the step where they detect divergence
and then raise. Re-running the same command resumes at that step, finds nothing left to train,
and exits 0, so `train && hcheck` goes on to read the refused checkpoint as if it were trained.
No recorded arm diverged. The finished trainers are not edited (their code hashes are recorded
by their arms); **the next trainer written uses this** (for C8′ (n1), the fork of `c8pm_train`):

    from core.train_guard import mark_done, mark_refused, refuse_if_marked, check_readable
    refuse_if_marked(run_dir)                       # first, before loading resume.pt
    ...
    if diverged:                                    # dv: the detector's first bad update
        save_state(s)
        mark_refused(run_dir, first_bad=start + dv, reason="diverged", detected=s)
        raise TrainRefused(...)
    if not math.isfinite(loss):
        mark_refused(run_dir, first_bad=s, reason="non-finite loss")
        raise TrainRefused(...)
    ...
    mark_done(run_dir, upto)                        # only after a segment ends cleanly
    ...
    check_readable(run_dir, step)                   # in any reader of run_dir/ckpt/step<N>

**Fails closed** (`/challenge-pr` on #418, finding 5): `check_readable` needs `done.json` to cover
the step, so a path that forgets `mark_refused` still leaves nothing readable past the last clean
finish. A refusal marks the **first bad update**, not the detection step (finding 1: a detector
that needs 50 bad losses, checked every 50 updates, fires 50–99 updates late). `clear_refusal`
also moves `resume.pt` aside (finding 2), so a cleared run restarts from its last clean state
instead of exiting as done. Not handled here (finding 3): a trainer whose divergence window is
per segment misses a divergence that spans a resume; the next trainer keeps its loss window in
the resume state.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

__all__ = ["TrainRefused", "MARKER", "DONE", "mark_refused", "refusal", "refuse_if_marked",
           "mark_done", "check_readable", "clear_refusal"]

MARKER, DONE = "refused.json", "done.json"


class TrainRefused(RuntimeError):
    """The run was refused (diverged, non-finite loss, a failed check) and has not been cleared."""


def _write(path: Path, body: dict) -> None:
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.chmod(name, 0o644)                           # mkstemp makes 0600; markers are shared reads
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(body, indent=1))     # json-writer: refusal marker, not a result record
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _read(path: Path) -> Optional[dict]:
    return json.loads(path.read_text()) if path.exists() else None


def mark_refused(run_dir, first_bad: int, reason: str, detected: Optional[int] = None) -> Path:
    """Record the refusal before raising: `first_bad` is the first update of the bad stretch.
    A second refusal keeps the earliest `first_bad`."""
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / MARKER
    old = _read(p)
    if old is not None and int(old["first_bad"]) <= int(first_bad):
        return p
    _write(p, {"first_bad": int(first_bad), "detected": None if detected is None else int(detected),
               "reason": str(reason), "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return p


def refusal(run_dir) -> Optional[dict]:
    return _read(Path(run_dir) / MARKER)


def refuse_if_marked(run_dir) -> None:
    """Call before resuming: a refused run does not resume, and does not exit 0 as done."""
    r = refusal(run_dir)
    if r is not None:
        raise TrainRefused(f"{run_dir}: refused from update {r['first_bad']} ({r['reason']}, {r['at']}); "
                           "clear_refusal(run_dir, why) only if that is understood")


def mark_done(run_dir, upto: int) -> Path:
    """After a segment ends cleanly at `upto`: checkpoints up to it become readable."""
    d = Path(run_dir)
    if refusal(d) is not None:
        raise TrainRefused(f"{run_dir}: mark_done on a refused run")
    old = _read(d / DONE)
    upto = max(int(upto), int(old["upto"]) if old else 0)
    _write(d / DONE, {"upto": upto, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return d / DONE


def check_readable(run_dir, step: int) -> None:
    """Call in a reader: a checkpoint is read only if a clean segment finished at or past it and
    it is before any refused stretch."""
    d = Path(run_dir)
    r = refusal(d)
    if r is not None and int(step) >= int(r["first_bad"]):
        raise TrainRefused(f"{run_dir}: step {step} is at or after the refused stretch from "
                           f"{r['first_bad']} ({r['reason']})")
    done = _read(d / DONE)
    if done is None or int(step) > int(done["upto"]):
        raise TrainRefused(f"{run_dir}: step {step} is past the last clean finish "
                           f"({'none' if done is None else done['upto']})")


def clear_refusal(run_dir, why: str, resume_name: str = "resume.pt") -> Path:
    """The one way past a refusal. Keeps the old marker, with the reason, beside the run, and
    moves the resume state aside so the next run restarts from its last clean state."""
    if not str(why).strip():
        raise TrainRefused("clear_refusal needs a reason")
    d = Path(run_dir)
    r = refusal(d)
    if r is None:
        raise TrainRefused(f"{run_dir}: nothing to clear")
    n = len(list(d.glob("refused.*.cleared.json")))
    moved = None
    if (d / resume_name).exists():
        moved = d / f"{resume_name}.refused.{n}"
        os.replace(d / resume_name, moved)
    out = d / f"refused.{n}.cleared.json"
    _write(out, {**r, "cleared": str(why), "cleared_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "resume_moved_to": None if moved is None else moved.name})
    (d / MARKER).unlink()
    return out
