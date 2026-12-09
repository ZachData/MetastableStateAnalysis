"""C8′ (s1′h) (`design-C8ps1h.md`): the 5/6/7-update 1.58 arms' trainer, its rates, saves and recipe."""
import inspect
import json

import pytest

from trackC_writeup import c8ps1g_train as tg
from trackC_writeup import c8ps1h_train as th

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


@pytest.mark.parametrize("arm,span", [("BKd158w5_R", 5), ("BKd158w6_R", 6), ("BKd158w7_R", 7)])
def test_rate_is_158_over_the_arms_window_only(arm, span):
    assert th.SEED_ORDER == tg.SEED_ORDER == 1 and th.until(arm) == 352 and th.SAVES[arm] == tg.SAVES["BKd158q_R"]
    assert th.rate(arm, 257) == th.rate(arm, 256 + span) == 1.58
    for s in (257 + span, 272, 352):
        assert th.rate(arm, s) == 1.0
    for s in (256, 353):
        with pytest.raises(th.C8ps1hTrainRefused):
            th.rate(arm, s)


def test_table_and_root():
    assert th.ARMS == ("BKd158w5_R", "BKd158w6_R", "BKd158w7_R", "BKd158w6b_R") and th.ROOT.name == "s1h"
    assert th.SPAN["BKd158w6b_R"] == th.SPAN["BKd158w6_R"] and th.FACTOR["BKd158w6b_R"] == th.FACTOR["BKd158w6_R"]
    with pytest.raises(th.C8ps1hTrainRefused):
        th.rate("BKd158q_R", 258)
    assert th.EARLY6 == tg.EARLY6


def test_check_recipe(tmp_path):
    m = {"init": ["A0", 256, "moments as B_K (c4pdf_bk._moments)"], "seed_order": 1, "factor": 1.4227,
         "window": [257, 272], "until": 352, "saves": [272, 280, 288, 304, 320, 336, 352],
         "perm_sha256": "83bd16f5e932", "n_micro": 512, "compile": True}
    d = tmp_path / "c8p" / "n1" / "BKM_R"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(m))
    assert th.check_recipe("BKd158w6_R", tmp_path)["window"] == [257, 262]


def test_the_whole_module_is_s1g_s_but_for_the_table_root_and_names():
    sub = (("C8ps1hTrainRefused", "C8ps1gTrainRefused"), ("design-C8ps1h", "design-C8ps1g"),
           ("c8ps1h_train", "c8ps1g_train"))
    for name, fn in inspect.getmembers(th, inspect.isfunction):
        if fn.__module__ != th.__name__:
            continue
        a = inspect.getsource(fn)
        for x, y in sub:
            a = a.replace(x, y)
        assert a == inspect.getsource(getattr(tg, name)), name
