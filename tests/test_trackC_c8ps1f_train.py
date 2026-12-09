"""C8′ (s1′f) (`design-C8ps1f.md`): the half-window 1.58 arm's trainer, its rate, saves and recipe."""
import json

import pytest

from trackC_writeup import c8ps1e_train as te
from trackC_writeup import c8ps1f_train as tf

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_rate_is_158_over_the_half_window_only():
    assert tf.ARMS == ("BKd158h_R",) and tf.SEED_ORDER == te.SEED_ORDER == 1
    assert tf.until("BKd158h_R") == 352 and tf.SAVES["BKd158h_R"] == te.SAVES["BKd158_R"]
    assert tf.rate("BKd158h_R", 257) == tf.rate("BKd158h_R", 264) == 1.58
    for s in (265, 272, 273, 352):
        assert tf.rate("BKd158h_R", s) == 1.0
    for s in (256, 353):
        with pytest.raises(tf.C8ps1fTrainRefused):
            tf.rate("BKd158h_R", s)
    with pytest.raises(tf.C8ps1fTrainRefused):
        tf.rate("BKd158_R", 260)
    assert tf.EARLY6 == te.EARLY6 and tf.ROOT.name == "s1f"


def _meta(tmp_path, **kw):
    m = {"init": ["A0", 256, "moments as B_K (c4pdf_bk._moments)"], "seed_order": 1, "factor": 1.4227,
         "window": [257, 272], "until": 352, "saves": [272, 280, 288, 304, 320, 336, 352],
         "perm_sha256": "83bd16f5e932", "n_micro": 512, "compile": True}
    m.update(kw)
    d = tmp_path / "c8p" / "n1" / "BKM_R"
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(m))
    return tmp_path


def test_check_recipe_copies_bkm_r_with_the_half_window(tmp_path):
    rec = tf.check_recipe("BKd158h_R", _meta(tmp_path))
    assert rec["recipe_of"] == "BKM_R" and rec["factor"] == 1.58 and rec["window"] == [257, 264]
    for bad in ({"seed_order": 2}, {"factor": 1.58}, {"saves": [288]}, {"window": [257, 264]}):
        with pytest.raises(tf.C8ps1fTrainRefused):
            tf.check_recipe("BKd158h_R", _meta(tmp_path, **bad))


def test_the_loop_is_s1e_s_but_for_the_window_and_strings():
    """Only the header, the arm table, the window per arm and names differ from `c8ps1e_train.py`."""
    import inspect
    for fn in ("train",):
        a = inspect.getsource(getattr(te, fn)).replace("C8ps1eTrainRefused", "X").replace("design-C8ps1e", "D")
        b = inspect.getsource(getattr(tf, fn)).replace("C8ps1fTrainRefused", "X").replace("design-C8ps1f", "D")
        assert a == b
