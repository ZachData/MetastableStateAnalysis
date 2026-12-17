"""Pure tests for trackC_writeup/c8p_spike.py (post hoc beside C8′ (s3q))."""
import pytest

from trackC_writeup import c8p_spike as sp

pytestmark = pytest.mark.pure


def _log(lo=257, hi=288, loss=1.0, g=2.0):
    return {s: {"loss": loss + (s - lo) * 0.0, "grad_norm": g} for s in range(lo, hi + 1)}


def test_window_means_averages_each_span():
    lg = _log()
    for s in range(257, 273):
        lg[s]["loss"] = float(s - 257)          # 0..15, mean 7.5
    for s in range(273, 289):
        lg[s]["grad_norm"] = 1.0 if s % 2 else 3.0
    w = sp.window_means(lg)
    assert w["window"]["loss"] == pytest.approx(7.5)
    assert w["after"]["grad_norm"] == pytest.approx(2.0)


def test_window_means_refuses_a_missing_step():
    lg = _log()
    del lg[280]
    with pytest.raises(sp.C8pSpikeRefused):
        sp.window_means(lg)


def test_rank_corr_monotone_and_reversed():
    assert sp.rank_corr([1, 2, 3, 4], [10, 20, 30, 41]) == pytest.approx(1.0)
    assert sp.rank_corr([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_rank_corr_ties_take_average_ranks():
    # x ties at the top; Spearman on average ranks equals Pearson on (1, 2, 3.5, 3.5) against (1, 2, 3, 4)
    import numpy as np
    want = float(np.corrcoef([1, 2, 3.5, 3.5], [1, 2, 3, 4])[0, 1])
    assert sp.rank_corr([0.1, 0.2, 0.9, 0.9], [1, 2, 3, 4]) == pytest.approx(want)


def test_every_arm_names_a_pinned_read():
    assert set(u for u, _, _ in sp.ARMS.values()) <= set(sp.READS)
    assert all(len(pin) == 12 for _, pin in sp.READS.values())
