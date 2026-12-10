"""C10 U1's reader on planted series (design-C10.md, known answer 2) and its lean rules."""
import numpy as np
import pytest

from trackC_writeup import c10_u1 as c

pytestmark = pytest.mark.pure


def test_grids_and_cells():
    assert len(c.RUNS) == 37 and len(c.SEVENTY) == 17 and len(c.SEEDS410) == 10
    assert len(c.POLY) == 18 and len(c.C4_GRID) == 29 and len(c.D_GRID) == 77
    assert c.D_GRID[:3] == (0, 4, 8) and c.D_GRID[32] == 128 and c.D_GRID[-2:] == (976, 1000)
    assert c.RUNS["pythia-410m"]["hub"] == c.HUB_MAIN and c.RUNS["pythia-160m-seed3"]["hub"] == c.HUB_STORE


def test_planted_known_answer_passes_on_every_real_grid():
    r = c.known_planted()
    assert r["pass"], r["failures"][:5]


def test_first_minimum_on_a_tie_and_zero_share():
    g = c.POLY
    E = np.full((10, len(g)), 0.5)
    E[:, 5] = 0.0
    E[:, 9] = 0.0
    r = c.read_run(E, g, [0, 0])
    assert r["s_star"] == g[5] and r["d"] == 0.5 and r["z_at_s_star"] == 1.0 and r["readable"]


def test_a_dip_inside_inits_band_is_no_date():
    rng = np.random.default_rng(1)
    g = c.C4_GRID
    E = rng.uniform(0.0, 1.0, size=(48, len(g)))       # wide scatter: init band contains any median
    E[:, 7] -= 0.02
    assert not c.read_run(np.clip(E, 0, 1), g, [0, 1])["readable"]


def test_refuses_a_grid_mismatch():
    with pytest.raises(c.C10Refused):
        c.read_run(np.zeros((4, 3)), c.POLY, [0, 0])


def _rows(d70=0.2, d410=0.45, s=None, readable=True):
    rows = {r: {"d": d70, "s_star": 1000, "readable": readable} for r in c.RUNS}
    for r in c.SEEDS410:
        rows[r]["d"] = d410
    for r, v in (s or {}).items():
        rows[r]["s_star"] = v
    return rows


def test_leans_hold_fail_and_unread():
    s = {"pythia-70m-warmup01": 2000, "F": 64, "Fp": 64, "A0": 512, "A0p": 512}
    L = c.leans(_rows(s=s))
    assert L["L1"]["label"] == L["L2"]["label"] == L["L3"]["label"] == "holds"
    rows = _rows(s=s)
    rows["Fh"]["d"] = 0.3
    rows["pythia-410m-seed4"]["d"] = 0.4
    L = c.leans(rows)
    assert L["L1"]["runs_at_or_over_0.3"] == ["Fh"] and L["L2"]["seeds_at_or_under_0.4"] == ["pythia-410m-seed4"]
    L = c.leans(_rows(s={**s, "pythia-70m-warmup01": 1000}))
    assert L["L3"]["label"] == "fails: (i)"
    L = c.leans(_rows(s={**s, "Fp": 1000}))
    assert L["L3"]["label"] == "fails: (ii)"
    rows = _rows(s=s)
    rows["A0"]["readable"] = False
    assert c.leans(rows)["L3"]["label"] == "unread"
