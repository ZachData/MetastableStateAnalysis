"""
core/train_guard.py — a refused training run stays refused across re-runs.

The hole (CodeRabbit on #409, parked at C8′ (m) U1b, carried at (m)'s close to ROADMAP §8 C8′'s
harness list): nine trainers (`c8pm_train`, `c8p`, `c8ph`, `c8pj`, `c8_train`, `c8_causal`,
`c4pdf_bk`, `c4pdf_train`, `c4pc_train`) save `resume.pt` at the step where they detect divergence
and then raise. Re-running the same command resumes at that step, finds nothing left to train,
and exits 0, so `train && hcheck` goes on to read the refused checkpoint as if it were trained.
No recorded arm diverged. The finished trainers are not edited (their code hashes are recorded
by their arms); **the next trainer written uses this**:

    from core.train_guard import mark_refused, refuse_if_marked, check_readable
    refuse_if_marked(run_dir)                 # first thing, before loading resume.pt
    ...
    if diverged:
        save_state(s)
        mark_refused(run_dir, s, f"diverged at update {dv}")   # then raise
        raise TrainRefused(...)
    ...
    check_readable(run_dir, step)             # in any reader of run_dir/ckpt/step<N>

The marker is `refused.json` in the run directory. Only `clear_refusal(run_dir, why)` removes it,
renaming it to `refused.<n>.cleared.json` with the reason added, so a cleared refusal stays on disk.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

__all__ = ["TrainRefused", "MARKER", "mark_refused", "refusal", "refuse_if_marked",
           "check_readable", "clear_refusal"]

MARKER = "refused.json"


class TrainRefused(RuntimeError):
    """The run was refused (diverged, non-finite loss, a failed check) and has not been cleared."""


def _write(path: Path, body: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(body, indent=1))
    os.replace(tmp, path)


def mark_refused(run_dir, step: int, reason: str) -> Path:
    """Record the refusal before raising. A second refusal keeps the earliest step."""
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / MARKER
    old = refusal(d)
    if old is not None and int(old["step"]) <= int(step):
        return p
    _write(p, {"step": int(step), "reason": str(reason),
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return p


def refusal(run_dir) -> Optional[dict]:
    p = Path(run_dir) / MARKER
    return json.loads(p.read_text()) if p.exists() else None


def refuse_if_marked(run_dir) -> None:
    """Call before resuming: a refused run does not resume, and does not exit 0 as done."""
    r = refusal(run_dir)
    if r is not None:
        raise TrainRefused(f"{run_dir}: refused at step {r['step']} ({r['reason']}, {r['at']}); "
                           "clear_refusal(run_dir, why) only if that is understood")


def check_readable(run_dir, step: int) -> None:
    """Call in a reader: no checkpoint at or after a refused step is read."""
    r = refusal(run_dir)
    if r is not None and int(step) >= int(r["step"]):
        raise TrainRefused(f"{run_dir}: step {step} is at or after the refusal at {r['step']} "
                           f"({r['reason']})")


def clear_refusal(run_dir, why: str) -> Path:
    """The one way past a refusal; keeps the old marker, with the reason, beside the run."""
    if not str(why).strip():
        raise TrainRefused("clear_refusal needs a reason")
    d = Path(run_dir)
    r = refusal(d)
    if r is None:
        raise TrainRefused(f"{run_dir}: nothing to clear")
    n = len(list(d.glob("refused.*.cleared.json")))
    out = d / f"refused.{n}.cleared.json"
    _write(out, {**r, "cleared": str(why), "cleared_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    (d / MARKER).unlink()
    return out
