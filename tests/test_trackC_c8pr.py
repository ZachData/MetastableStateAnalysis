"""C8′ (r)'s rules (`design-C8pr.md`): R_curv's known-answer gate and thresholds, R_disp's noise gate."""
import pytest

from trackC_writeup import c8pr_rules as rr

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_curv_rows():
    assert rr.r_curv(60.0, 15.0, 14.94, True)["R_curv"] == rr.EARLY_SHARP
    assert rr.r_curv(15.0, 60.0, 14.94, True)["R_curv"] == rr.LATE_SHARP
    assert rr.r_curv(20.0, 15.0, 14.94, True)["R_curv"] == rr.CURV_SAME
    assert rr.r_curv(30.0, 15.0, 14.94, True)["R_curv"] == rr.EARLY_SHARP      # exactly 2×
    assert rr.r_curv(60.0, 15.0, 16.0, True)["R_curv"] == rr.CHECK_FAILED      # known answer 7 % off
    assert rr.r_curv(60.0, 15.0, 14.94, False)["R_curv"] == rr.CHECK_FAILED
    with pytest.raises(rr.C8prRuleRefused):
        rr.r_curv(-1.0, 15.0, 14.94, True)


def test_disp_rows():
    d = {rr.EARLY_D: 3.0, rr.LATE_D: 1.0}
    null = {rr.EARLY_D[1]: 0.5, rr.LATE_D[1]: 0.5}
    assert rr.r_disp(d, null)["R_disp"] == rr.MORE_EARLY
    assert rr.r_disp({rr.EARLY_D: 1.0, rr.LATE_D: 3.0}, null)["R_disp"] == rr.MORE_LATE
    assert rr.r_disp({rr.EARLY_D: 1.2, rr.LATE_D: 1.0}, null)["R_disp"] == rr.DISP_SAME
    assert rr.r_disp({rr.EARLY_D: 3.0, rr.LATE_D: 0.4}, null)["R_disp"] == rr.NOISE
    # at exactly the threshold (#471 round 2): ≥ 1.5 reads "more early", 1/1.5 reads "more late"
    assert rr.r_disp({rr.EARLY_D: 1.5, rr.LATE_D: 1.0}, null)["R_disp"] == rr.MORE_EARLY
    assert rr.r_disp({rr.EARLY_D: 1.0, rr.LATE_D: 1.5}, null)["R_disp"] == rr.MORE_LATE
