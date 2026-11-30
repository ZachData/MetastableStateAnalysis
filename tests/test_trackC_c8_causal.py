"""C8 U3 (`trackC_writeup/c8_causal_rules.py`): the joint table, the checks, the placement of c (CPU)."""
import pytest

from trackC_writeup import c8_causal_rules as r

pytestmark = pytest.mark.deps  # the rules import trackA_force.a1a for REPO


def test_warm_rows_untouched_by_other_arms():
    assert r.WARM_ROWS == (4_097_024, 4_097_024 + 64 * 1024)
    ok = r.check_rows(7_320_644)
    assert ok["pass"] and not ok["meets_held_out"]
    assert not r.check_rows(4_100_000)["pass"]            # the shard too short


def test_up_rate_factor_span():
    assert r.up_rate_factor(256, 2.0) == 1.0
    assert [r.up_rate_factor(s, 2.0) for s in (257, 272)] == [2.0, 2.0]
    assert r.up_rate_factor(273, 2.0) == 1.0


def test_tolerance_and_secant():
    assert r.up_tol(0.1699, 0.1159) == pytest.approx(0.0027)
    with pytest.raises(r.C8CausalRuleRefused):
        r.up_tol(0.1, 0.2)
    assert r.first_guess(0.1699, 0.1159) == pytest.approx(1.4659, abs=1e-4)
    # a linear drift d = 0.1159 c is solved in one secant step
    trials = [(1.0, 0.1159), (1.2, 0.1159 * 1.2)]
    assert r.next_c(trials, 0.1699) == pytest.approx(0.1699 / 0.1159)
    assert r.next_c([(1.0, 0.1), (1.1, 0.1001)], 0.5) == r.C_BOUNDS[1]   # clamped


def test_hw_reads_s4_only():
    fw = {4: 0.05, 16: 0.2, 48: 0.37}
    f2 = {4: 0.0868, 16: 0.2263, 48: 0.3796}
    f1, f1r = {4: 0.08682541, 16: 0.2263, 48: 0.3791}, {4: 0.08682539, 16: 0.2263, 48: 0.3795}
    assert r.hw(fw, f2, f1, f1r)["pass"]
    assert not r.hw({**fw, 4: 0.0868}, f2, f1, f1r)["pass"]       # same as F² at 4 within the spread


def test_hup():
    a = {257: 0.03, 260: 0.08, 272: 0.169}
    bp = {257: 0.0331, 260: 0.0822, 272: 0.1699}
    bk = {257: 0.0110, 260: 0.0393, 272: 0.1159}
    bk2 = {257: 0.0110, 260: 0.0393, 272: 0.1159}
    assert r.hup(a, bp, bk, bk2)["pass"]
    assert not r.hup({**a, 272: 0.160}, bp, bk, bk2)["pass"]      # 0.0099 > 0.0027


def test_hup_against_bk_with_a_spread():
    # CodeRabbit on #392: B_K and BK2 apart at both early steps, so "apart from B_K" must exceed that
    bp = {257: 0.0331, 260: 0.0822, 272: 0.1699}
    bk = {257: 0.0110, 260: 0.0393, 272: 0.1159}
    bk2 = {257: 0.0130, 260: 0.0423, 272: 0.1159}                 # spreads 0.0020, 0.0030
    inside = {257: 0.0125, 260: 0.0415, 272: 0.1699}              # reach met, within the spread at both
    assert r.hup(inside, bp, bk, bk2)["reach_ok"] and not r.hup(inside, bp, bk, bk2)["pass"]
    one_out = {**inside, 260: 0.0430}                             # past the spread at 260 only
    assert r.hup(one_out, bp, bk, bk2)["pass"]


@pytest.mark.parametrize("fw,up,want", [
    (False, True, "large early steps, not fresh moments as such"),
    (True, True, "large early steps at either state"),
    (False, False, "fresh moments themselves"),
    (True, False, "the init and the trained state differ: no joint claim"),
    (None, True, "no reading"), (False, None, "no reading")])
def test_joint(fw, up, want):
    assert r.joint(fw, up) == want


def test_r_iv_and_d5():
    assert r.r_iv({"a": True, "b": True}, True) == "holds"
    assert r.r_iv({"a": True, "b": False}, True) == "does not hold"
    assert r.r_iv({"a": True}, False) == "refused"
    assert r.d5_runs(True, {"a": False, "b": False})
    assert not r.d5_runs(True, {"a": True, "b": False})
    assert not r.d5_runs(False, {"a": False})
    assert r.viii_label({"present": False}) == "none to 1000"
    assert r.viii_label({"present": True, "onset": 640}) == "transient, onset 640"


@pytest.mark.xfail(strict=True, reason="CodeRabbit on #392: the frozen r_iv (hash in P-SCH10) does not refuse "
                   "an empty gate; U3's reading had three gated arms, so it is disclosed, not edited")
def test_r_iv_refuses_an_empty_gate():
    assert r.r_iv({}, True) == "refused"
