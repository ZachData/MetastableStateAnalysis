"""S4′ U3b: the τ rule of `trackS_subspace/s4p_u3b.py` (pure)."""
import numpy as np
import pytest

from trackS_subspace import s4p_u3b as b

pytestmark = pytest.mark.pure


def test_median_top_uniform_rows():
    S = np.zeros((40, 40))                     # uniform causal rows: top = 1 / (i + 1)
    assert b.median_top(S) == pytest.approx(np.median([1 / (i + 1) for i in range(16, 40)]))


def test_choose_tau_sharpens_a_flat_positional_score():
    n = 64
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    P = -0.05 * np.abs(i - 1 - j)              # prefers the previous token, weakly
    assert b.median_top(P) < 0.5
    t = b.choose_tau(P, e=4)
    assert t["condensable"] and t["median_top"] >= 0.8
    assert t["median_top_half"] is None or t["median_top_half"] < 0.8
    assert b.median_top((t["tau"] / 2) * P / 2) < 0.8 or t["tau"] == 1


def test_choose_tau_refuses_a_constant_score():
    t = b.choose_tau(np.zeros((40, 40)), e=4)  # ties everywhere: no τ condenses it
    assert not t["condensable"] and t["tau"] is None


def test_sharpened_scales_only_the_planted_head():
    from trackS_subspace import s4p_u3 as u3
    orig = u3.split
    calls = []
    u3.split = lambda w, l, g, h, p: (np.ones((2, 2)), "C", "X")
    try:
        with b.sharpened(1, 3, 8.0):
            assert (u3.split(None, 1, 3, None, None)[0] == 8).all()
            assert (u3.split(None, 1, 2, None, None)[0] == 1).all()
        assert (u3.split(None, 1, 3, None, None)[0] == 1).all()
    finally:
        u3.split = orig
