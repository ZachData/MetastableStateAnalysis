"""C8′ (s2⁹) (`design-C8ps2i.md`): R_cs, Spearman's ρ with ties, κ, the switch contrast, the arm table."""
import math

import pytest

from trackC_writeup import c8ps2i as ci

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_planted_calibration():
    S = [0.18, 0.32, 0.78, 1.63, 1.45, 2.41, 0.14, 0.24, 1.03, 1.03]
    down = [-s for s in S]                                    # more excess, calmer
    assert ci.r_cs(True, ci.spearman(down, S)) == ci.CALM
    assert ci.r_cs(True, ci.spearman(S, S)) == ci.LOUD
    shuffled = [0.3, -0.2, 0.1, -0.4, 0.5, 0.0, -0.1, 0.2, -0.3, 0.4]
    assert abs(ci.spearman(shuffled, S)) < 0.6 and ci.r_cs(True, ci.spearman(shuffled, S)) == ci.NONE
    assert ci.r_cs(False, -1.0) == ci.s1.CHECK_FAILED


def test_spearman_ties_and_bounds():
    assert ci.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert ci.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert list(ci.ranks([1.0, 1.0, 3.0])) == [1.5, 1.5, 3.0]
    assert ci.r_cs(True, -0.6) == ci.CALM and ci.r_cs(True, 0.6) == ci.LOUD and ci.r_cs(True, 0.59) == ci.NONE
    with pytest.raises(ci.C8ps2iRefused):
        ci.spearman([1, 1, 1], [1, 2, 3])


def test_kappa_and_delta():
    a = {t: 2.0 for t in range(265, 273)}
    b = {t: 1.0 for t in range(265, 273)}
    assert ci.kappa(a, b, ci.W_POST) == pytest.approx(math.log(2))
    with pytest.raises(ci.C8ps2iRefused):
        ci.kappa({265: 1.0}, b, ci.W_POST)
    assert ci.delta({"a": 1.0, "b": 3.0, "c": 0.0}, ["a", "b"], ["c"]) == 2.0


def test_lr_ok():
    log = {t: {"lr": 1e-3 * (1.58 if t in (257, 258) else 1.0)} for t in range(257, 273)}
    assert ci.lr_ok(log, (257, 258)) and not ci.lr_ok(log, (257,))


def test_arm_table():
    assert len(ci.ARMS) == 10 and set(ci.ON262) == {"BKd158sk_R", "BKd158w6_R", "BKd158w6b_R", "BKd158h_R",
                                                   "BKd158sk_3", "BKd158w6_3"}
    assert all(max(v[2]) <= 264 for v in ci.ARMS.values())           # every arm at the peak over 265–272
    assert ci.W_POST == (265, 272) and 261 not in ci.ARMS["BKd158sk_R"][2]
