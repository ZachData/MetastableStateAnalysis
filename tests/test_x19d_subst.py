"""trackC_writeup/x19d_subst.py: the five readouts' rules on arrays with known answers (the pass itself: `test_x19d_subst_smoke.py`)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trackC_writeup import x19d_subst as s  # noqa: E402

pytestmark = pytest.mark.pure


def test_write_coeff_recovers_a_planted_multiple_of_the_context_mean():
    rng = np.random.default_rng(0)
    h = rng.standard_normal((20, 8))
    mu = s.context_mean(h)
    assert mu[0] == pytest.approx(h[0]) and mu[4] == pytest.approx(h[:5].mean(0))
    assert s.write_coeff(-0.3 * mu, h) == pytest.approx(-0.3)
    assert s.write_coeff(np.zeros_like(h), h) == 0.0


def test_break_depth_sums_falls_only():
    assert s.break_depth([1.0, 0.5, 0.75, 0.75, 0.6]) == pytest.approx(0.5 + 0.2)


@pytest.mark.parametrize("d,dr,want", [
    (0.9, 0.0, "no difference larger than the bar"),
    (-1.0, 5.0, "no difference larger than the bar"),
    (2.0, None, "differs; no sham"),
    (1.5, 0.9, "differs, not separated from the sham"),
    (3.0, 2.5, "differs, as the rotated constraint does"),
    (3.0, 0.5, "differs, beyond the rotated constraint"),
    (-3.0, 3.0, "differs, beyond the rotated constraint"),
    (2.0, 4.0, "differs, less than the rotated constraint"),
])
def test_label(d, dr, want):
    assert s.label(d, dr, 1.0) == want


def test_blind_names_the_q_no_planted_edit_moves():
    seeds = [dict.fromkeys(s.QS, 0.0), dict.fromkeys(s.QS, 1.0)]
    plain = dict.fromkeys(s.QS, 0.5)
    moved = {**plain, "attn": 2.0, "part": -1.0}
    assert s.blind(plain, [moved], seeds) == ["mlp", "brk", "rank"]


def test_reading_needs_a0_and_pi():
    assert "nothing is read" in s.reading({}, {"A0": None, "Pi": None, "PiR": None}, [])["label"]
