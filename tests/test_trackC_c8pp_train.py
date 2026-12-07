"""C8′ (p)'s trainer (`design-C8pp.md`): each dose arm is BKM_3's schedule with only the factor
changed, its saves hold every state the read takes, it trains on the third order, and the recipe check
reads BKM_3's meta.json (skipped off the local box)."""
import json

import pytest

from trackC_writeup import c8ph_rules as rh
from trackC_writeup import c8pn2_train as t3
from trackC_writeup import c8pp_train as tp

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_rates_are_bkm3s_with_the_factor_changed():
    for arm, c in tp.FACTOR.items():
        for s in range(257, 353):
            assert tp.rate(arm, s) == rh.rate_factor(s, c)
            assert (tp.rate(arm, s) == c) == (t3.rate("BKM_3", s) == 1.4227)
    with pytest.raises(tp.C8ppTrainRefused):
        tp.rate("BKd158_3", 353)
    with pytest.raises(tp.C8ppTrainRefused):
        tp.rate("BKd146_3", 256)
    with pytest.raises(tp.C8ppTrainRefused):
        tp.rate("BKM_3", 260)


def test_doses_lie_where_the_design_puts_them():
    assert tp.FACTOR["BKd146_3"] == pytest.approx((1.4227 + rh.C_UP) / 2, abs=1e-4)
    assert tp.FACTOR["BKd158_3"] > rh.C_UP
    assert tp.SEED_ORDER3 == t3.SEED_ORDER3


def test_saves_hold_the_read_states():
    for arm in tp.ARMS:
        assert tp.SAVES[arm] == t3.SAVES["BKM_3"]
        assert tp.until(arm) == 352


@pytest.mark.skipif(not (tp.HDD / tp.BASE[1] / "meta.json").exists(), reason="the local box's arms")
def test_check_recipe_on_real_meta(tmp_path):
    for arm in tp.ARMS:
        r = tp.check_recipe(arm)
        assert r["base_perm_sha256"] == "f35f66d80f48" and r["factor"] == tp.FACTOR[arm]
    meta = json.loads((tp.HDD / tp.BASE[1] / "meta.json").read_text())
    for key, val in (("seed_order", 1), ("factor", 1.5054), ("window", [257, 273]), ("saves", [272])):
        d = tmp_path / key / tp.BASE[1]
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({**meta, key: val}))
        with pytest.raises(tp.C8ppTrainRefused):
            tp.check_recipe("BKd146_3", hdd=tmp_path / key)
