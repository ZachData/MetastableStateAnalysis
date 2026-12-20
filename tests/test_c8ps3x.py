"""C8′ (s3x)'s pure parts: ranks, Spearman, the amended 'orders' rule, the reductions and the planted preflight."""
from itertools import permutations

import numpy as np
import pytest

from trackC_writeup import c8ps3x as x

pytestmark = pytest.mark.deps                               # the preflight imports torch


def test_ranks_average_ties():
    assert list(x.ranks([3.0, 1.0, 2.0])) == [3.0, 1.0, 2.0]
    assert list(x.ranks([1.0, 1.0, 2.0])) == [1.5, 1.5, 3.0]


def test_spearman_matches_closed_form_without_ties():
    rng = np.random.default_rng(1)
    for _ in range(20):
        p = rng.permutation(6)
        d2 = float(((np.arange(6) - p) ** 2).sum())
        rho, ties = x.spearman(np.arange(6.0), p.astype(float))
        assert rho == pytest.approx(1 - 6 * d2 / 210)
        assert not ties


def test_orders_admits_exactly_one_adjacent_swap():
    S = list(range(6))
    count = sum(x.orders(x.spearman(S, list(p))[0]) for p in permutations(S))
    assert count == 12                                     # tools/math_checks/s3x_orders_bound.py
    assert x.orders(x.spearman(S, [1, 0, 2, 3, 4, 5])[0])
    assert not x.orders(x.spearman(S, [1, 0, 3, 2, 4, 5])[0])


def test_reductions():
    r = x.reductions(dHd=8.0, gd=-2.0, gg=4.0, dd=4.0, eta=0.5)
    assert r["K1"] == 2.0
    assert r["K2"] == pytest.approx(2.0 / 4.0)
    assert r["K3"] == pytest.approx(1.0 + 0.5 * 0.25 * 8.0)


def test_read_table_nominates_only_an_ordering_candidate():
    S = dict(zip(x.STATES, [5.0, 0.46, 0.97, 2.93, 3.17, 1.64]))
    t = {s: {"K1": S[s], "K2": -S[s], "K3": 0.0 + i} for i, s in enumerate(x.STATES)}
    r = x.read_table(t, S)
    assert r["orders"] == {"K1": True, "K2": True, "K3": False}
    assert r["nominated"] == ["K1", "K2"]


def test_preflight_passes():
    assert x.preflight()["pass"]
