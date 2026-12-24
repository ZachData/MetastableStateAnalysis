"""trackC_writeup/x19d_read.py: the pilot's bars on planted logs (design-X19d.md P1-P4)."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trackC_writeup import x19d_read as r  # noqa: E402


def _log(losses, start=0, wall=27.0):
    out = [{"segment": {"from": start}}]
    for i, x in enumerate(losses):
        out.append({"step": start + i + 1, "loss": x, "wall_s": wall * (i + 1)})
    return out


def test_a_resumed_segment_wins_and_missing_updates_refuse():
    lines = _log([5.0, 4.0]) + _log([3.0], start=1)
    s = r.by_step(lines)
    assert s[2]["loss"] == 3.0
    assert r.mean_loss(s, range(1, 3)) == 4.0
    with pytest.raises(r.X19dReadError, match="1 update"):
        r.mean_loss(s, range(1, 4))


def test_seconds_per_update_does_not_span_a_resume():
    assert r.seconds_per_update(_log([1, 1, 1], wall=20) + _log([1, 1], start=3, wall=30)) == pytest.approx(20.0)


def test_p1_needs_half_of_a0_at_every_saved_step_from_128():
    a0 = {64: 0.5, 128: 0.5, 512: 0.6}
    assert r.p1_pen({128: 0.25, 512: 0.3}, a0)["pass"]                 # 64 is not asked
    assert not r.p1_pen({128: 0.26, 512: 0.1}, a0)["pass"]
    with pytest.raises(r.X19dReadError):
        r.p1_pen({128: 0.1}, a0)


def test_p4_an_arm_that_stops_learning_fails():
    assert r.p4(3.7, 4.93)["pass"]
    assert not r.p4(4.95, 4.93)["pass"]                                 # no better than A0 at 500
    assert r.p4(3.85, 4.93, pi_loss=3.7)["pass"]                        # within 5 % of Pi
    assert not r.p4(3.9, 4.93, pi_loss=3.7)["pass"]
