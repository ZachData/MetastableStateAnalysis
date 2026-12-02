"""core/train_guard.py: a refused run stays refused across re-runs (the #409 CodeRabbit hole)."""
import json

import pytest

from core.train_guard import (TrainRefused, check_readable, clear_refusal, mark_refused, refusal,
                              refuse_if_marked)

pytestmark = pytest.mark.pure


def _trainer(run_dir, upto, diverge_at=None):
    """The shape of c8pm_train's loop: resume state, nothing-to-train exit, divergence stop."""
    refuse_if_marked(run_dir)
    state = run_dir / "resume.json"
    start = json.loads(state.read_text())["step"] if state.exists() else 0
    if upto <= start:
        return "nothing_to_train"
    for s in range(start + 1, upto + 1):
        if s == diverge_at:
            state.write_text(json.dumps({"step": s}))       # the hole: saved at the refused step
            mark_refused(run_dir, s, "diverged")
            raise TrainRefused(f"diverged at {s}")
    state.write_text(json.dumps({"step": upto}))
    return "done"


def test_a_rerun_after_divergence_refuses_instead_of_exiting_as_done(tmp_path):
    with pytest.raises(TrainRefused, match="diverged at 7"):
        _trainer(tmp_path, upto=7, diverge_at=7)
    with pytest.raises(TrainRefused, match="refused at step 7"):
        _trainer(tmp_path, upto=7)                          # without the guard: "nothing_to_train"


def test_readers_refuse_checkpoints_at_or_after_the_refused_step(tmp_path):
    mark_refused(tmp_path, 300, "diverged")
    check_readable(tmp_path, 299)
    for step in (300, 352):
        with pytest.raises(TrainRefused, match="at or after the refusal at 300"):
            check_readable(tmp_path, step)


def test_the_earliest_refusal_is_kept(tmp_path):
    mark_refused(tmp_path, 300, "first")
    mark_refused(tmp_path, 320, "later")
    assert refusal(tmp_path)["step"] == 300
    mark_refused(tmp_path, 290, "earlier")
    assert refusal(tmp_path)["reason"] == "earlier"


def test_clearing_needs_a_reason_and_leaves_a_trace(tmp_path):
    mark_refused(tmp_path, 300, "diverged")
    with pytest.raises(TrainRefused, match="needs a reason"):
        clear_refusal(tmp_path, " ")
    out = clear_refusal(tmp_path, "a loss spike from a bad batch, re-run from 275")
    refuse_if_marked(tmp_path)                              # cleared: resumes
    kept = json.loads(out.read_text())
    assert kept["step"] == 300 and kept["cleared"].startswith("a loss spike")
    with pytest.raises(TrainRefused, match="nothing to clear"):
        clear_refusal(tmp_path, "again")
