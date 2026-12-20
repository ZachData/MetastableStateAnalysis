"""C10 U2r (`trackC_writeup/c10_u2r.py`): the paired date rule on a planted dip and a planted null; L3's wording."""
import numpy as np
import pytest

from trackC_writeup import c10_u2r as r

pytestmark = pytest.mark.pure  # numpy and core.records only


def test_paired_date_reads_a_planted_dip_and_not_a_flat_series():
    rng = np.random.default_rng(0)
    E = r.null_series(48, 18, 0.01, rng)
    E[:, 10] -= 0.15
    pd = r.paired_date(E, np.random.default_rng(1), 1000)
    assert pd["i"] == 10 and pd["readable"] and pd["median_delta"] < -0.1
    flat = np.full((48, 18), 0.5)
    assert not r.paired_date(flat, np.random.default_rng(2), 200)["readable"]


def test_null_series_and_within_sd():
    rng = np.random.default_rng(3)
    E = r.null_series(48, 29, 0.02, rng)
    assert E.shape == (48, 29) and E.min() >= 0 and E.max() <= 1
    grid = [0, 1, 2, 4, 8, 16, 32, 64] + list(range(100, 2200, 100))
    assert abs(r.within_sd(E, grid) - 0.02) < 0.005


def test_l3_wording():
    rows = {k: {"s_star": 1000, "readable_paired": True} for k in r.L3_RUNS}
    rows["pythia-70m-warmup01"]["s_star"] = 2000
    rows["F"]["s_star"], rows["Fp"]["s_star"] = 32, 48
    ok = {k: True for k in r.L3_RUNS}
    assert r.l3(rows, ok)["label"] == "holds"
    assert r.l3(rows, {**ok, "A0": False})["label"] == "unread (rule fails its null)"
    rows["pythia-70m-seed1"]["readable_paired"] = False
    assert r.l3(rows, ok)["label"] == "unread"
