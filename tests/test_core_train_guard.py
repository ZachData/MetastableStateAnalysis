"""core/train_guard.py: a refused run stays refused across re-runs (the #409 CodeRabbit hole),
including the two breaks `/challenge-pr` on #418 showed."""
import json

import pytest

from core.train_guard import (TrainRefused, check_readable, clear_refusal, mark_done, mark_refused,
                              refusal, refuse_if_marked)

pytestmark = pytest.mark.pure


def _trainer(run_dir, upto, bad_from=None, detect_lag=0):
    """The shape of c8pm_train's loop: resume state, nothing-to-train exit, a divergence stop
    that fires `detect_lag` updates after the bad stretch begins."""
    refuse_if_marked(run_dir)
    state = run_dir / "resume.pt"
    start = json.loads(state.read_text())["step"] if state.exists() else 0
    if upto <= start:
        return "nothing_to_train"
    for s in range(start + 1, upto + 1):
        if bad_from is not None and s == bad_from + detect_lag:
            state.write_text(json.dumps({"step": s}))       # the hole: saved at the detected step
            mark_refused(run_dir, first_bad=bad_from, reason="diverged", detected=s)
            raise TrainRefused(f"diverged, detected at {s}")
    state.write_text(json.dumps({"step": upto}))
    mark_done(run_dir, upto)
    return "done"


def test_a_rerun_after_divergence_refuses_instead_of_exiting_as_done(tmp_path):
    with pytest.raises(TrainRefused, match="detected at 7"):
        _trainer(tmp_path, upto=7, bad_from=7)
    with pytest.raises(TrainRefused, match="refused from update 7"):
        _trainer(tmp_path, upto=7)                          # without the guard: "nothing_to_train"


def test_saves_inside_the_bad_stretch_are_unreadable_though_detection_is_late(tmp_path):
    """#418 finding 1: bad from 290, detected at 350; saves 304, 320, 336 must not read."""
    mark_done(tmp_path, 288)
    with pytest.raises(TrainRefused):
        _trainer(tmp_path, upto=352, bad_from=290, detect_lag=60)
    check_readable(tmp_path, 288)
    for step in (290, 304, 320, 336, 350):
        with pytest.raises(TrainRefused, match="refused stretch from 290"):
            check_readable(tmp_path, step)


def test_clearing_moves_resume_aside_so_the_rerun_trains_again(tmp_path):
    """#418 finding 2: after a clear, the re-run must not print nothing_to_train."""
    with pytest.raises(TrainRefused):
        _trainer(tmp_path, upto=10, bad_from=10)
    out = json.loads(clear_refusal(tmp_path, "a bad batch, understood").read_text())
    assert out["resume_moved_to"] == "resume.pt.refused.0" and out["first_bad"] == 10
    assert _trainer(tmp_path, upto=10) == "done"
    check_readable(tmp_path, 10)


def test_fails_closed_without_a_clean_finish(tmp_path):
    """#418 finding 5: a path that forgets mark_refused still leaves nothing readable."""
    with pytest.raises(TrainRefused, match="past the last clean finish \\(none\\)"):
        check_readable(tmp_path, 1)
    mark_done(tmp_path, 300)
    check_readable(tmp_path, 300)
    with pytest.raises(TrainRefused, match="past the last clean finish \\(300\\)"):
        check_readable(tmp_path, 301)
    mark_done(tmp_path, 250)                                # an earlier segment does not lower it
    check_readable(tmp_path, 300)


def test_the_earliest_refusal_is_kept_and_done_refuses_on_a_refused_run(tmp_path):
    mark_refused(tmp_path, 300, "first")
    mark_refused(tmp_path, 320, "later")
    assert refusal(tmp_path)["first_bad"] == 300
    mark_refused(tmp_path, 290, "earlier")
    assert refusal(tmp_path)["reason"] == "earlier"
    with pytest.raises(TrainRefused, match="mark_done on a refused run"):
        mark_done(tmp_path, 400)


def test_clearing_needs_a_reason(tmp_path):
    mark_refused(tmp_path, 300, "diverged")
    with pytest.raises(TrainRefused, match="needs a reason"):
        clear_refusal(tmp_path, " ")
    clear_refusal(tmp_path, "ok")
    with pytest.raises(TrainRefused, match="nothing to clear"):
        clear_refusal(tmp_path, "again")
