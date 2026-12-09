"""C8′ (s2⁸) (`design-C8ps2h.md`): the skip arm's trainer: its rate, saves, recipe, and the copy."""
import inspect
import json

import pytest

from trackC_writeup import c8ps1h_train as th
from trackC_writeup import c8ps2h_train as tk

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

A = "BKd158sk_R"


def test_rate_skips_261_only():
    assert tk.ARMS == (A,) and tk.until(A) == 352 and tk.SAVES[A] == th.SAVES["BKd158w6_R"]
    assert [tk.rate(A, s) for s in range(257, 265)] == [1.58, 1.58, 1.58, 1.58, 1.0, 1.58, 1.0, 1.0]
    assert sum(tk.rate(A, s) == 1.58 for s in range(257, 353)) == 5
    # against (s1′h)'s arms: w5's rate at 261, w6's at 262
    assert th.rate("BKd158w5_R", 261) == 1.58 and th.rate("BKd158w5_R", 262) == 1.0
    assert th.rate("BKd158w6_R", 262) == tk.rate(A, 262) == 1.58
    for s in (256, 353):
        with pytest.raises(tk.C8ps2hTrainRefused):
            tk.rate(A, s)
    assert tk.ROOT.name == "s2h" and tk.EARLY6 == th.EARLY6


def test_check_recipe_records_the_skip(tmp_path):
    m = {"init": ["A0", 256, "moments as B_K (c4pdf_bk._moments)"], "seed_order": 1, "factor": 1.4227,
         "window": [257, 272], "until": 352, "saves": [272, 280, 288, 304, 320, 336, 352],
         "perm_sha256": "83bd16f5e932", "n_micro": 512, "compile": True}
    d = tmp_path / "c8p" / "n1" / "BKM_R"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(m))
    rec = tk.check_recipe(A, tmp_path)
    assert rec["window"] == [257, 262] and rec["skip"] == [261]


def test_only_rate_and_check_recipe_differ_from_s1h():
    sub = (("C8ps2hTrainRefused", "C8ps1hTrainRefused"), ("design-C8ps2h", "design-C8ps1h"),
           ("c8ps2h_train", "c8ps1h_train"))
    for name, fn in inspect.getmembers(tk, inspect.isfunction):
        if fn.__module__ != tk.__name__ or name in ("rate", "check_recipe"):
            continue
        a = inspect.getsource(fn)
        for x, y in sub:
            a = a.replace(x, y)
        assert a == inspect.getsource(getattr(th, name)), name
