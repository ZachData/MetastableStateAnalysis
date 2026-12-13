"""C5 M1ad (`design-C5m1ad.md`): the label rule and the drop bookkeeping on planted series."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1ad as m


def test_label_rule():
    assert m.label(0.9, 0.1) == "removes the drops"
    assert m.label(0.9, 0.6) == "collateral"
    assert m.label(0.1, 0.0) == "does not remove them"
    assert m.label(0.6, 0.2) == "not separable"
    assert m.sentence(["collateral", "collateral", "not read"]) == "collateral"


def test_drops_of_counts_a_planted_fall():
    # moments of a cloud whose E falls at one transition: m1 = 1 at state 0, then a smaller value; only k = 1 nonzero
    base = np.zeros((25, 24)); base[:, 0] = np.linspace(0.2, 0.3, 25); base[10:, 0] -= 0.05      # one fall at t = 10
    rec = {"variants": {"base": {"raw": base.tolist(), "cen": base.tolist()}}}
    M = {(0, 512, p): rec for p in m.V1}
    n, S = m.drops_of(M, 0, 512, "base", "raw", 1.0)
    assert n == len(m.V1) and S > 0
