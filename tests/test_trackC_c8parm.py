"""C8′ (p⁗)'s rules (`design-C8parm.md`): the arm's re-run bar, b* = max(b_L, b_A), R_pq, R_spread."""
import numpy as np
import pytest

from trackC_writeup import c8parm_rules as ra

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

TAUS = list(ra.TAUS)
N = 128


def _S(mean, seed=0, spread=0.1):
    v = mean + spread * np.random.default_rng(seed).standard_normal(N)
    return {k: v.tolist() for k in TAUS}


def _all(a=0.18, b=0.18, lo=0.0, early=5.0, spread=0.1):
    return {ra.ARM: _S(a, 1, spread), ra.RERUN: _S(b, 2, spread), "BKL_3": _S(lo, 3), ra.EARLY_MATCH: _S(early, 4)}


def test_rows():
    P, A = ra.PRESENT, ra.ABSENT
    assert ra.r_pq(True, False, P, P) == ra.REP
    assert ra.r_pq(True, False, P, A) == ra.NOREP
    assert ra.r_pq(True, False, A, P) == ra.NOREP
    assert ra.r_pq(True, False, A, A) == ra.WITHIN
    assert ra.r_pq(False, False, P, P) == ra.CHECK_FAILED
    assert ra.r_pq(True, True, P, P) == ra.DIVERGED
    assert ra.r_spread(True, False, 0.2, 0.066) == ra.SPREAD_UP
    assert ra.r_spread(True, False, 0.05, 0.066) == ra.SPREAD_NOT


def test_replicates_when_both_runs_clear_both_bars():
    res = ra.read(_all(a=0.5, b=0.5, spread=0.05), 0.066, True, True, False, TAUS)
    assert res["pass"] and res["R_pq"] == ra.REP
    assert res["b_star"] == pytest.approx(max(0.066, res["b_A"]))


def test_a_large_arm_spread_raises_the_bar():
    # the two runs differ by 0.4 per item on average: b_A ≈ 0.4 swallows a 0.18 and a 0.58 excess alike
    res = ra.read(_all(a=0.18, b=0.58, spread=0.05), 0.066, True, True, False, TAUS)
    assert res["b_A"] > 0.3 and res["R_spread"] == ra.SPREAD_UP
    assert res["presence"][ra.ARM]["class"] == ra.ABSENT
    assert res["R_pq"] == ra.NOREP


def test_within_spread():
    res = ra.read(_all(a=0.03, b=0.03, spread=0.05), 0.066, True, True, False, TAUS)
    assert res["R_pq"] == ra.WITHIN


def test_checks_and_refusals():
    assert ra.read(_all(), 0.066, False, True, False, TAUS)["R_pq"] == ra.CHECK_FAILED
    assert not ra.read(_all(early=0.0), 0.066, True, True, False, TAUS)["pass"]
    S = _all()
    S.pop(ra.RERUN)
    assert ra.read(S, 0.066, True, True, True, TAUS)["R_pq"] == ra.DIVERGED
    with pytest.raises(ra.C8parmRuleRefused):
        ra.read(S, 0.066, True, True, False, TAUS)
    with pytest.raises(ra.C8parmRuleRefused):
        ra.read(_all(), 0.066, True, True, False, TAUS[:1])
    with pytest.raises(ra.C8parmRuleRefused):
        ra.read(_all(), 0.0, True, True, False, TAUS)


def test_M_is_rerun_minus_arm():
    res = ra.read(_all(a=0.1, b=0.3, spread=0.0), 0.066, True, True, False, TAUS)
    assert res["beside"]["M"][ra.BAR_TAU]["mean"] == pytest.approx(0.2)
