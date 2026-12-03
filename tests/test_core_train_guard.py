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


# ---------------------------------------------------------------------------
# Mutation gaps (2026-12-03, Blocked 205 (a)): each states the guarantee it checks.
# ---------------------------------------------------------------------------

STAMP = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$"


def test_markers_carry_their_fields_and_a_parseable_stamp(tmp_path):
    """A later reader (and clear_refusal's record) depends on these names; `detected` is the
    detection step beside `first_bad` (#418 finding 1)."""
    import re
    run = tmp_path / "deep" / "run"                         # parents made
    mark_refused(run, first_bad=290, reason="diverged", detected=350)
    r = refusal(run)
    assert r["first_bad"] == 290 and r["detected"] == 350 and r["reason"] == "diverged"
    assert re.match(STAMP, r["at"])
    assert refusal(tmp_path / "other") is None              # no marker
    mark_refused(tmp_path / "nodet", 5, "nan loss")
    assert refusal(tmp_path / "nodet")["detected"] is None
    out = json.loads(clear_refusal(run, "understood: a bad batch").read_text())
    assert out["cleared"] == "understood: a bad batch" and re.match(STAMP, out["cleared_at"])
    assert out["first_bad"] == 290 and out["resume_moved_to"] is None
    done = json.loads(mark_done(run, 10).read_text())
    assert done["upto"] == 10 and re.match(STAMP, done["at"])


def test_a_second_refusal_at_the_same_update_keeps_the_first_record(tmp_path):
    """'Keeps the earliest first_bad': a tie is not earlier, so the first reason stands."""
    mark_refused(tmp_path, 300, "first", detected=350)
    mark_refused(tmp_path, 300, "second", detected=399)
    assert refusal(tmp_path)["reason"] == "first" and refusal(tmp_path)["detected"] == 350


def test_done_at_zero_makes_only_step_zero_readable(tmp_path):
    """Fails closed: a segment that finished at 0 does not make step 1 readable."""
    mark_done(tmp_path, 0)
    check_readable(tmp_path, 0)
    with pytest.raises(TrainRefused, match=r"past the last clean finish \(0\)"):
        check_readable(tmp_path, 1)


def test_markers_are_world_readable_and_their_temp_file_sits_beside_them(tmp_path, monkeypatch):
    import tempfile
    from pathlib import Path
    seen = []
    real = tempfile.mkstemp

    def spy(*a, **k):
        fd, name = real(*a, **k)
        seen.append(name)
        return fd, name
    monkeypatch.setattr(tempfile, "mkstemp", spy)
    p = mark_refused(tmp_path, 3, "x")
    assert p.stat().st_mode & 0o777 == 0o644
    (name,) = seen
    assert Path(name).parent == tmp_path and Path(name).name.startswith("refused.json.")
    assert name.endswith(".tmp") and not Path(name).exists()
    assert p.read_text().startswith('{\n "first_bad": 3,')          # indent 1, as the records


def test_a_failed_marker_write_leaves_no_temp_file(tmp_path):
    from core import train_guard as tg
    with pytest.raises(TypeError):
        tg._write(tmp_path / "x.json", {"bad": object()})
    assert list(tmp_path.iterdir()) == []


def test_refusal_messages(tmp_path):
    mark_refused(tmp_path, 7, "diverged")
    with pytest.raises(TrainRefused, match=r"refused from update 7 \(diverged, .*\); "
                                           r"clear_refusal\(run_dir, why\) only if that is understood$"):
        refuse_if_marked(tmp_path)
    with pytest.raises(TrainRefused, match=r"^clear_refusal needs a reason$"):
        clear_refusal(tmp_path, "")
