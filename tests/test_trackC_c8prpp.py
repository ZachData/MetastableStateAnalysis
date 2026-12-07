"""C8′ (r″)'s rules (`design-C8prpp.md`): the Rayleigh check, R_state, R_cost."""
import pytest

from trackC_writeup import c8prpp as rp

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

LAM = {"256": 100.0, "288": 12.7}


def _q(e256, l256, e288, l288):
    return {"256": {"d_E": e256, "d_L": l256}, "288": {"d_E": e288, "d_L": l288}}


def test_check_is_the_rayleigh_bound():
    assert rp.check(_q(50, 40, 10, 9), LAM)
    assert not rp.check(_q(50, 40, 14, 9), LAM)          # 14 > 12.7 × 1.02
    assert rp.check(_q(50, 40, 12.9, 9), LAM)            # within 2 %


def test_state_rows():
    assert rp.r_state(True, _q(50, 40, 10, 9))["R_state"] == rp.S_EARLY
    assert rp.r_state(True, _q(5, 4, 10, 9))["R_state"] == rp.S_LATE
    assert rp.r_state(True, _q(50, 12, 10, 9))["R_state"] == rp.S_NEITHER
    assert rp.r_state(False, _q(50, 40, 10, 9))["R_state"] == rp.CHECK_FAILED


def test_cost_rows():
    assert rp.r_cost(True, _q(1.0, 0.5, 0.2, 0.1))["R_cost"] == rp.C_EARLY
    assert rp.r_cost(True, _q(0.1, 0.1, 0.5, 0.5))["R_cost"] == rp.C_LATE
    assert rp.r_cost(True, _q(1.0, 0.1, 0.2, 0.1))["R_cost"] == rp.C_NEITHER
    assert rp.r_cost(True, _q(1.0, -0.1, 0.2, 0.1))["R_cost"] == rp.C_NEG
