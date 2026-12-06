"""C8′ (n2)'s trainer (`design-C8pn2.md`): each arm's schedule is its BKR-order counterpart's, the saves
hold every state the read takes, the third order is a new permutation of the same rows, and the
recipe check reads the counterparts' meta.json (skipped off the local box)."""
import numpy as np
import pytest

from trackC_writeup import c8p_rules as r8p
from trackC_writeup import c8ph_rules as rh
from trackC_writeup import c8pm_train as mt
from trackC_writeup import c8pn2_train as t3
from trackC_writeup import c8popp_train as pt

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_rates_are_the_counterparts():
    for s in range(257, 353):
        assert t3.rate("BKup_3", s) == rh.rate_factor(s, rh.C_UP)
        assert t3.rate("BKM_3", s) == rh.rate_factor(s, 1.4227)
    for s in range(257, 385):
        assert t3.rate("BKL_3", s) == r8p.late_rate_factor(s)
        assert t3.rate("BK_3", s) == pt.rate(s) == 1.0
    with pytest.raises(t3.C8pn2TrainRefused):
        t3.rate("BKM_3", 353)
    with pytest.raises(t3.C8pn2TrainRefused):
        t3.rate("BK_3", 256)


def test_saves_hold_the_read_states():
    assert t3.SAVES["BK_3"] == pt.SAVES
    assert set(t3.EARLY6) <= set(t3.SAVES["BKup_3"]) and set(t3.EARLY6) <= set(t3.SAVES["BKM_3"])
    assert set(t3.LATE6) <= set(t3.SAVES["BKL_3"])
    assert t3.until("BKup_3") == t3.until("BKM_3") == 352 and t3.until("BKL_3") == t3.until("BK_3") == 384


def test_third_order_is_new_permutation_of_same_rows():
    p1, p3 = mt.order(), t3.order3()
    assert sorted(p3.tolist()) == sorted(p1.tolist())
    assert not np.array_equal(p1, p3) and not np.array_equal(p3, mt.order(None))


@pytest.mark.skipif(not (t3.HDD / "c8p/opp/BK_R/meta.json").exists(), reason="the local box's arms")
def test_check_recipe_on_real_meta():
    for arm in t3.ARMS:
        r = t3.check_recipe(arm)
        assert r["recipe_perm_sha256"] == "83bd16f5e932"
    bad = dict(t3.RECIPE)
    bad["BKM_3"] = ("BKM_R", "c8p/n1/BKM_R", 1.40, 256)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(t3, "RECIPE", bad)
        with pytest.raises(t3.C8pn2TrainRefused, match="1.4"):
            t3.check_recipe("BKM_3")
