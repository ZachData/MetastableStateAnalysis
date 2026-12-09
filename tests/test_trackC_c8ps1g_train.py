"""C8′ (s1′g) (`design-C8ps1g.md`): the four-update 1.58 arm's trainer, its rate, saves and recipe."""
import inspect
import json

import pytest

from trackC_writeup import c8ps1f_train as tf
from trackC_writeup import c8ps1g_train as tg

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_rate_is_158_over_four_updates_only():
    assert tg.ARMS == ("BKd158q_R",) and tg.SEED_ORDER == tf.SEED_ORDER == 1
    assert tg.until("BKd158q_R") == 352 and tg.SAVES["BKd158q_R"] == tf.SAVES["BKd158h_R"]
    assert tg.rate("BKd158q_R", 257) == tg.rate("BKd158q_R", 260) == 1.58
    for s in (261, 264, 272, 352):
        assert tg.rate("BKd158q_R", s) == 1.0
    for s in (256, 353):
        with pytest.raises(tg.C8ps1gTrainRefused):
            tg.rate("BKd158q_R", s)
    with pytest.raises(tg.C8ps1gTrainRefused):
        tg.rate("BKd158h_R", 260)
    assert tg.ROOT.name == "s1g" and tg.EARLY6 == tf.EARLY6


def test_check_recipe_copies_bkm_r_with_four_updates(tmp_path):
    m = {"init": ["A0", 256, "moments as B_K (c4pdf_bk._moments)"], "seed_order": 1, "factor": 1.4227,
         "window": [257, 272], "until": 352, "saves": [272, 280, 288, 304, 320, 336, 352],
         "perm_sha256": "83bd16f5e932", "n_micro": 512, "compile": True}
    d = tmp_path / "c8p" / "n1" / "BKM_R"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(m))
    rec = tg.check_recipe("BKd158q_R", tmp_path)
    assert rec["recipe_of"] == "BKM_R" and rec["factor"] == 1.58 and rec["window"] == [257, 260]


def test_the_whole_module_is_s1f_s_but_for_the_table_root_and_names():
    """Every function of `c8ps1g_train` is `c8ps1f_train`'s with the names changed."""
    sub = (("C8ps1gTrainRefused", "C8ps1fTrainRefused"), ("design-C8ps1g", "design-C8ps1f"),
           ("c8ps1g_train", "c8ps1f_train"))
    for name, fn in inspect.getmembers(tg, inspect.isfunction):
        if fn.__module__ != tg.__name__:
            continue
        a = inspect.getsource(fn)
        for x, y in sub:
            a = a.replace(x, y)
        assert a == inspect.getsource(getattr(tf, name)), name
