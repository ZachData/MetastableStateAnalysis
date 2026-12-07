"""C8′ (p⁵)'s rules (`design-C8pearly.md`): R_spreadE against 2 b_E, R_repM against max(b_E, b_M)."""
import numpy as np
import pytest

from trackC_writeup import c8pearly as pe

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

TAUS = list(pe.TAUS)


def _S(mean, seed, spread=0.1, n=200):
    v = mean + spread * np.random.default_rng(seed).standard_normal(n)
    return {k: v.tolist() for k in TAUS}


def test_rows():
    assert pe.r_spread_e(True, 0.07, 0.031) == pe.SP_UP
    assert pe.r_spread_e(True, 0.06, 0.031) == pe.SP_SAME
    assert pe.r_spread_e(False, 0.07, 0.031) == pe.CHECK_FAILED
    P, A = pe.PRESENT, "absent"
    assert pe.r_rep_m(True, P, P) == pe.REP
    assert pe.r_rep_m(True, P, A) == pe.NOREP
    assert pe.r_rep_m(True, A, A) == pe.WITHIN


def test_replicates_when_close():
    res = pe.read_rules(_S(0.53, 1, 0.05), _S(0.53, 2, 0.05), 0.031, True, TAUS)
    assert res["R_repM"] == pe.REP and res["R_spreadE"] == pe.SP_SAME


def test_large_spread_swallows():
    res = pe.read_rules(_S(0.2, 1, 0.05), _S(0.8, 2, 0.05), 0.031, True, TAUS)
    assert res["R_spreadE"] == pe.SP_UP and res["presence"][pe.ARM]["class"] != pe.PRESENT


def test_refusals():
    with pytest.raises(pe.C8pearlyRefused):
        pe.read_rules(_S(0.5, 1), _S(0.5, 2), 0.0, True, TAUS)
    with pytest.raises(pe.C8pearlyRefused):
        pe.read_rules(_S(0.5, 1), _S(0.5, 2), 0.031, True, TAUS[:1])
