"""S4′ U2's Q2′ / Q5′ rules and the self score (`trackS_subspace/s4p_u2.py`)."""
import numpy as np
import pytest

from trackS_subspace import s4p_u2 as u

pytestmark = pytest.mark.pure


def test_separated_needs_gap_beyond_spread():
    x = u.separated([10, 11, 12], [20, 21, 22])
    assert x == {"side": "before", "gap": 8, "spread": 2, "separated": True}
    assert u.separated([20, 21, 22], [10, 11, 12])["side"] == "after"
    assert not u.separated([10, 11, 18], [20, 21, 22])["separated"]         # gap 2, spread 8
    y = u.separated([10, 21, 12], [20, 30, 22])                              # overlapping
    assert y["side"] is None and not y["separated"]
    assert not u.separated([10, 12, 14], [18, 19, 20])["separated"]         # gap 4 == spread 4


def test_q2_transition_readings():
    r = u.q2_transition({"plain": [50, 51, 52], "hapax": [80, 81, 82], "random": [49, 50, 53]})
    assert r["reading"] == "moves because copying's gradient is gone"
    r = u.q2_transition({"plain": [50, 51, 52], "hapax": [80, 81, 82], "random": [79, 83, 84]})
    assert r["reading"] == "moved, not beyond less signal"
    r = u.q2_transition({"plain": [50, 60, 70], "hapax": [55, 65, 75], "random": [50, 51, 52]})
    assert r["reading"] == "not moved beyond the seed spread"
    # separated from both, on opposite sides: the design's "otherwise" (CodeRabbit on #479), flagged beside
    r = u.q2_transition({"plain": [50, 51, 52], "hapax": [60, 61, 62], "random": [70, 71, 72]})
    assert r["reading"] == "not moved beyond the seed spread" and r["beside_separated_both_opposite_sides"]
    r = u.q2_transition({"plain": [50, None, 52], "hapax": [60, 61, 62], "random": [70, 71, 72]})
    assert r["reading"] == "not asked" and r["why"].startswith("8 of 9")


def test_q2_precondition():
    assert u.q2_precondition({"plain": [0.2, 0.3, 0.25], "hapax": [0.1, 0.15, 0.12],
                              "random": [0.2, 0.22, 0.3]})["holds"]
    r = u.q2_precondition({"plain": [0.2, 0.3, 0.25], "hapax": [0.1, 0.21, 0.12], "random": [0.2, 0.22, 0.3]})
    assert not r["holds"] and r["reading"] == "Hapax does not suppress induction on this toy"


def test_q5_never_forms():
    assert u.q5_never_forms([None, None], [0.5, 0.5], 0.01)["never_forms"]
    assert u.q5_never_forms([100, 200], [0.015, 0.019], 0.01)["never_forms"]      # both below 0.02
    assert not u.q5_never_forms([100, None], [0.015, 0.03], 0.01)["never_forms"]


def test_self_scores_diagonal_from_row_one():
    n = 4
    A = np.zeros((2, 1, 2, n, n))
    A[:, 0, 0] = np.eye(n)                                    # head 0 attends to itself
    A[:, 0, 1, :, 0] = 1.0                                    # head 1 attends to position 0 (row 0 is self)
    s = u.self_scores(A)
    assert s["0.0"] == pytest.approx(1.0) and s["0.1"] == pytest.approx(0.0)


def test_grid_pos():
    assert u.grid_pos([0, 1, 2, 300], 300) == 3 and u.grid_pos([0, 1], None) is None


def test_q2_paired_beside():
    p = u.q2_paired({"plain": [50, 51, None], "hapax": [60, 61, 62], "random": [55, 57, 59]})
    assert p["hapax_minus_plain"] == [10, 10, None] and p["hapax_minus_random"] == [5, 4, 3]


def test_heldout_max_rise():
    from trackS_subspace.s4p_u2_heldout import max_rise
    rows = [{"step": s, "x": v} for s, v in ((1, 5.0), (2, 4.0), (3, 4.1), (4, 4.3), (5, 3.0), (20_000, 9.0))]
    r = max_rise(rows, "x")
    assert abs(r["max_rise"] - 0.075) < 1e-12 and r["first_over_5pct"] == 4
