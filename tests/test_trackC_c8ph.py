"""C8′ (h)'s rules (`trackC_writeup/c8ph_rules.py`): pure, no torch."""
import pytest

from trackC_writeup import c8ph_rules as r

pytestmark = pytest.mark.deps  # the rules import trackA_force.a1a for REPO


def test_rate_is_c_only_on_257_272():
    assert r.rate_factor(257, 1.37) == 1.37
    assert r.rate_factor(272, 1.37) == 1.37
    assert r.rate_factor(273, 1.37) == 1.0
    with pytest.raises(r.C8phRuleRefused):
        r.rate_factor(256, 1.37)


def test_grids():
    assert r.T_STATES == (256, 257, 258, 260, 264, 268, 272, 280, 288, 304, 320, 336, 352, 384)
    assert r.saves("BKD") == tuple(range(256, 273))
    assert set(r.saves("BKM")) == set(r.T_STATES) | set(range(256, 273))
    assert r.until("BKM") == 384 and r.until("BKD") == 272
    with pytest.raises(r.C8phRuleRefused):
        r.saves("BKL")


def test_tolerances_are_fractions_of_the_overshoots_extra():
    assert r.TOL == pytest.approx(0.05 * (0.16954301132694385 - 0.11592275275358574))
    assert r.REP_TOL == pytest.approx(2 * r.TOL)
    # the accepted band lies strictly between B_K's and B_K↑'s increments
    assert r.INC_K < r.INC_L - r.TOL and r.INC_L + r.TOL < r.INC_UP


def test_first_guess_is_the_bracketing_secant():
    c = r.first_guess()
    assert c == pytest.approx(1 + (r.INC_L - r.INC_K) * 0.4658 / (0.16569265676448566 - r.INC_K))
    assert 1.36 < c < 1.38


def test_next_c_uses_the_other_side_then_the_last_two():
    over = r.next_c([(1.3684, r.INC_L + 0.005)])        # overshot: secant against U3's c = 1.0
    assert 1.0 < over < 1.3684
    under = r.next_c([(1.3684, r.INC_L - 0.005)])       # undershot: against U3's c = 1.4658
    assert 1.3684 < under < 1.4658
    two = r.next_c([(1.3, 0.150), (1.4, 0.160)])
    assert two == pytest.approx(1.3 + (r.INC_L - 0.150) / 0.1)
    assert r.next_c([]) == r.first_guess()
    assert r.next_c([(1.0, 0.0), (9.0, 1.0)]) <= r.C_BOUNDS[1]


def test_h_size_and_h_rep():
    assert r.h_size(r.INC_L + 0.002, r.INC_K)["pass"]
    assert not r.h_size(r.INC_L + 0.003, r.INC_K)["pass"]
    assert r.h_rep(0.001)["pass"] and not r.h_rep(0.006)["pass"]


def test_r_size_labels():
    t, n = {"a": True, "b": True}, {"a": False, "b": False}
    assert r.r_size(t, {"a": 280, "b": 280}, True).startswith("timing")
    assert r.r_size(n, {"a": None, "b": None}, True).startswith("size")
    assert r.r_size({"a": True, "b": False}, {"a": 280, "b": None}, True).startswith("mixed")
    assert r.r_size(t, {"a": 280, "b": 280}, False) == "refused"
    assert r.r_size(t, {"a": 256, "b": 280}, True).startswith("refused: an onset")
    with pytest.raises(r.C8phRuleRefused):
        r.r_size({}, {}, True)


def test_r_dense():
    ku = {s: 2.0 for s in range(256, 273)}
    ku[256] = 0.1                                       # the branch state is not read
    ku[262] = 0.9
    d = r.r_dense(ku, True, saved=(257, 258, 260, 264, 268, 272))
    assert d["R_dense"].startswith("not below") and d["at"] == 262
    assert d["beside"]["min_at_a_bkup_saved_state"] is False
    ku[263] = 0.5
    assert r.r_dense(ku, True)["R_dense"] == "below θ between saves"
    assert r.r_dense(ku, False)["R_dense"] == "refused"
    del ku[265]
    assert r.r_dense(ku, True)["R_dense"] == "refused"
