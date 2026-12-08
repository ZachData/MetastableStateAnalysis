"""C8′ (s2′b) (`design-C8ps2b.md`): R_co's order, the window statistics, and the wiring to order 1."""
import math

import numpy as np
import pytest

from trackC_writeup import c8ps2 as s2
from trackC_writeup import c8ps2b as sb

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_r_co_order():
    assert sb.r_co(True, -0.5, 0.3, 0.5) == sb.ALL
    assert sb.r_co(True, -0.5, 0.3, -0.1) == sb.ONE.format("c_g")
    assert sb.r_co(True, -0.5, 0.05, 0.2) == sb.ONE.format("B_simple")
    assert sb.r_co(True, -0.5, 0.1, 0.0) == sb.GONLY                 # both thresholds strict
    assert sb.r_co(True, -sb.TAU, 0.3, 0.5) == sb.NOCALM             # κ must be below −τ
    assert sb.r_co(False, -0.5, 0.3, 0.5) == sb.CHECK_FAILED


def _log(g, cg, f, B):
    return {t: {"g_norm": g, "c_g": cg, "f": f, "B_simple": B} for t in range(257, 321)}


def test_stats_closed_form():
    T, E = _log(2.0, -0.4, 0.5, 3.0), _log(1.0, 0.1, 0.45, 6.0)
    st = sb.stats(T, E)
    assert st["kappa"] == pytest.approx(math.log(0.5)) and st["dcg"] == pytest.approx(0.5)
    assert st["df"] == pytest.approx(-0.05) and st["beta"] == pytest.approx(math.log(2.0))
    E[265]["B_simple"] = -1e9                      # a median is not moved by one wild value
    assert sb.stats(T, E)["beta"] == pytest.approx(math.log(2.0))
    T2 = _log(2.0, -0.4, 0.5, -3.0)
    with pytest.raises(sb.C8ps2bRefused):
        sb.stats(T2, E)


def test_install_points_c8ps2_at_order_1(monkeypatch):
    from trackC_writeup import c8pm_train as mt
    from trackC_writeup import c8pn2_train as t3
    for mod, names in ((s2, ("ROOT", "FACTOR", "WINDOW", "START", "SAVES", "ORIG", "code_sha", "check_origs")),
                       (t3, ("order3",)), (mt, ("check_hook",))):
        for n in names:
            monkeypatch.setattr(mod, n, getattr(mod, n))
    sb.install()
    assert s2.rate("E1", 257) == 1.5054 and s2.rate("E1", 273) == 1.0 and s2.rate("T1", 300) == 1.0
    assert s2.code_sha() == sb.code_sha() and s2.ROOT == sb.ROOT
    perm = t3.order3()
    assert np.array_equal(perm, np.arange(perm[0], perm[0] + len(perm)))   # the identity: C4's order
    # an identity permutation's batches are C4's own (check 1 on a small fake row array)
    from trackC_writeup import c4_train as ct
    rows = np.arange(mt.WINDOW[1] * ct.BATCH * 2, dtype=np.int64).reshape(-1, 2)
    assert mt.check_hook(rows, perm)["batches_equal_c4"]
    with pytest.raises(sb.C8ps2bRefused):
        mt.check_hook(rows, perm[::-1].copy())
