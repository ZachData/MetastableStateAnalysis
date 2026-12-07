"""C8′ (s2) (`design-C8ps2.md`): the rules' order and the rate."""
import pytest

from trackC_writeup import c8ps2 as s2

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_rate():
    assert s2.rate("T", 257) == 1.0 and s2.rate("E", 257) == 1.58 and s2.rate("E", 272) == 1.58
    assert s2.rate("E", 273) == 1.0 and s2.rate("L", 289) == 1.58 and s2.rate("L", 305) == 1.0
    with pytest.raises(s2.C8ps2Refused):
        s2.rate("L", 288)


def test_rules_order():
    assert s2.r_bounce(True, -0.2, 0.0) == s2.EARLY_ONLY
    assert s2.r_bounce(True, -0.2, -0.3) == s2.BOTH
    assert s2.r_bounce(True, 0.0, -0.3) == s2.LATE_ONLY
    assert s2.r_bounce(True, -0.1, -0.1) == s2.NEITHER      # the threshold is strict
    assert s2.r_bounce(False, -0.2, 0.0) == s2.CHECK_FAILED
    assert s2.r_flip(True, 0.06, 0.0) == s2.F_EARLY_ONLY and s2.r_flip(True, 0.0, 0.0) == s2.F_NEITHER


def _log(lo, hi, cg, f):
    return {s: {"c_g": cg, "f": f, "c_u": 0.9} for s in range(lo, hi + 1)}


def test_read_rules_planted():
    T = _log(257, 320, 0.5, 0.3)
    T[260]["c_g"] = 0.52
    E = _log(257, 320, -0.2, 0.45)
    L = _log(289, 320, 0.45, 0.31)
    res = s2.read_rules({"T": T, "E": E, "L": L}, True)
    assert res["R_bounce"] == s2.EARLY_ONLY and res["R_flip"] == s2.F_EARLY_ONLY
    E[265]["c_g"] = float("nan")
    with pytest.raises(s2.C8ps2Refused):
        s2.read_rules({"T": T, "E": E, "L": L}, True)
