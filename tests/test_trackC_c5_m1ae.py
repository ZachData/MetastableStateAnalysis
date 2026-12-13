"""C5 M1ae (`design-C5m1ae.md`): K5 (shares sum to 1), the drop rule and the sentence on planted values."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1ae as m


def test_shares_sum_to_one():
    sa, sm, si = m.shares(-0.4, -0.1, -0.5)
    assert abs(sa + sm + si - 1.0) < 1e-12 and abs(sa - 0.25) < 1e-12 and abs(sm - 1.25) < 1e-12 and abs(si + 0.5) < 1e-12


def test_drops_use_the_breaks_own_rule_and_skip_state_24():
    full = np.linspace(1.0, 1.2, 25); full[5:] -= 0.05; full[24] = 0.1      # a fall at t = 5 (kept) and at t = 24 (not decomposed)
    assert m.drops_of(full) == [5]


def test_sentence():
    assert m.sentence(["MLP", "MLP", "split"]) == "MLP" and m.sentence(["MLP", "split", "attention"]) == "mixed" and m.sentence(["not read"] * 3) == "not read"
