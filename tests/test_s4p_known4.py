"""S4′ U1 known answer (iv)'s reader: the date rule and the band (synthetic; R2's calibration is in the CLI)."""
import numpy as np
import pytest

from trackS_subspace import s4p_known4 as k

pytestmark = pytest.mark.pure


def _sig(g, mid, peak):
    g = np.asarray(g, float)
    return list(peak / (1 + np.exp(-(g - mid) / (mid / 8))))


def test_a_planted_rise_is_dated_near_its_midpoint_and_banded():
    g = list(range(0, 40001, 100))
    r = k.date(_sig(g, 12000, 0.2), g)
    assert 11000 <= r["rise"] <= 12500 and k.verdict(r["rise"])
    r = k.date(_sig(g, 31000, 0.2), g)
    assert not k.verdict(r["rise"])                     # > 2 × 14146


def test_a_low_peak_reads_no_rise():
    g = list(range(0, 40001, 100))
    r = k.date(_sig(g, 12000, 0.05), g)
    assert r["rise"] is None and r["no_rise"] and not k.verdict(r["rise"])


def test_band_edges():
    assert k.verdict(7073) and k.verdict(28292) and not k.verdict(7072) and not k.verdict(28293)
