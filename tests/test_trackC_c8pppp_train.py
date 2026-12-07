"""C8′ (p″)'s trainer (`design-C8pppp.md`): each late dose arm is BKL_3's schedule with only the factor
changed, its saves hold every state the read takes, it trains on the third order, and the recipe check
reads BKL_3's meta.json (skipped off the local box)."""
import json

import pytest

from trackC_writeup import c8p_rules as r8p
from trackC_writeup import c8pn2_train as t3
from trackC_writeup import c8pppp_train as tq

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_rates_are_bkl3s_with_the_factor_changed():
    for arm, c in tq.FACTOR.items():
        for s in range(257, 385):
            assert (tq.rate(arm, s) == c) == (t3.rate("BKL_3", s) == r8p.C_LATE)
            assert tq.rate(arm, s) in (1.0, c)
        assert [s for s in range(257, 385) if tq.rate(arm, s) != 1.0] == list(range(289, 305))
    with pytest.raises(tq.C8ppppTrainRefused):
        tq.rate("BKLd158_3", 385)
    with pytest.raises(tq.C8ppppTrainRefused):
        tq.rate("BKLd170_3", 256)
    with pytest.raises(tq.C8ppppTrainRefused):
        tq.rate("BKL_3", 290)


def test_doses_lie_where_the_design_puts_them():
    assert tq.FACTOR["BKLd158_3"] == 1.58          # (p)'s top early dose, BKd158_3
    assert tq.FACTOR["BKLd170_3"] > tq.FACTOR["BKLd158_3"] > r8p.C_LATE
    assert tq.SEED_ORDER3 == t3.SEED_ORDER3


def test_saves_hold_the_read_states():
    for arm in tq.ARMS:
        assert tq.SAVES[arm] == t3.SAVES["BKL_3"]
        assert set(r8p.LATE_FROM + o for o in (32, 48, 64, 96)) <= set(tq.SAVES[arm])
        assert tq.until(arm) == 384


@pytest.mark.skipif(not (tq.HDD / tq.BASE[1] / "meta.json").exists(), reason="the local box's arms")
def test_check_recipe_on_real_meta(tmp_path):
    for arm in tq.ARMS:
        r = tq.check_recipe(arm)
        assert r["base_perm_sha256"] == "f35f66d80f48" and r["factor"] == tq.FACTOR[arm]
        assert r["window"] == [289, 304]
    meta = json.loads((tq.HDD / tq.BASE[1] / "meta.json").read_text())
    for key, val in (("seed_order", 1), ("factor", 1.4227), ("window", [257, 272]), ("saves", [288]),
                     ("until", 352)):
        d = tmp_path / key / tq.BASE[1]
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({**meta, key: val}))
        with pytest.raises(tq.C8ppppTrainRefused):
            tq.check_recipe("BKLd158_3", hdd=tmp_path / key)
