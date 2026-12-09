"""C8′ (s1′i) (`design-C8ps1i.md`): the order-3 window arms' trainer, and `c8_trainlog`'s two guards."""
import json

import pytest

from trackC_writeup import c8_trainlog as tl
from trackC_writeup import c8pp_train as tp
from trackC_writeup import c8ps1h_train as th
from trackC_writeup import c8ps1i_train as ti

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


@pytest.mark.parametrize("arm,high", [("BKd158w6_3", range(257, 263)), ("BKd158w5_3", range(257, 262)),
                                      ("BKd158q_3", range(257, 261)), ("BKd158w8_3", range(257, 265)),
                                      ("BKd158sk_3", (257, 258, 259, 260, 262))])
def test_rate_is_158_at_the_high_updates_only(arm, high):
    high = set(high)
    for s in range(257, 353):
        assert ti.rate(arm, s) == (1.58 if s in high else 1.0)
    for s in (256, 353):
        with pytest.raises(ti.C8ps1iTrainRefused):
            ti.rate(arm, s)


def test_skip_arm_is_peak_at_261_only():
    assert ti.rate("BKd158sk_3", 261) == 1.0 and ti.rate("BKd158sk_3", 262) == 1.58
    assert ti.rate("BKd158sk_3", 263) == 1.0


def test_same_windows_as_order_r_and_order_3s_recipe():
    for a3, ar in (("BKd158w6_3", "BKd158w6_R"), ("BKd158w5_3", "BKd158w5_R"), ("BKd158w6b_3", "BKd158w6b_R")):
        assert [ti.rate(a3, s) for s in range(257, 353)] == [th.rate(ar, s) for s in range(257, 353)]
    assert ti.SEED_ORDER == tp.SEED_ORDER3 == 2 and ti.BASE == tp.BASE
    assert all(ti.SAVES[a] == tp.SAVES["BKd158_3"] for a in ti.ARMS) and ti.EARLY6 == th.EARLY6
    assert ti.ROOT.name == "s1i" and all(ti.until(a) == 352 for a in ti.ARMS)


def _base_meta(tmp_path, **kw):
    m = {"init": ["A0", 256, "moments as B_K (c4pdf_bk._moments)"], "seed_order": 2, "factor": 1.4227,
         "window": [257, 272], "until": 352, "saves": [272, 280, 288, 304, 320, 336, 352],
         "perm_sha256": "f35f66d80f48", "n_micro": 512, "compile": True, **kw}
    d = tmp_path / "c8p" / "n2" / "BKM_3"
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(m))


def test_check_recipe(tmp_path):
    _base_meta(tmp_path)
    r = ti.check_recipe("BKd158sk_3", tmp_path)
    assert r["recipe_of"] == "BKM_3" and r["window"] == [257, 262] and r["high"] == [257, 258, 259, 260, 262]
    assert r["base_perm_sha256"] == "f35f66d80f48"
    _base_meta(tmp_path, seed_order=1)
    with pytest.raises(ti.C8ps1iTrainRefused):
        ti.check_recipe("BKd158w6_3", tmp_path)


def test_train_uses_both_guards():
    import inspect
    src = inspect.getsource(ti.train)
    assert "tl.repair_tail(" in src and "tl.check_resume(" in src and "tl.resume_body(" in src
    assert "c8_trainlog" in ti.codes()


# ---------------------------------------------------------------- c8_trainlog

def test_repair_tail_drops_a_torn_last_line(tmp_path):
    p = tmp_path / "train_log.jsonl"
    p.write_text('{"step": 257}\n{"step": 258}\n{"step": 25')
    r = tl.repair_tail(p)
    assert r["dropped_bytes"] == len('{"step": 25') and p.read_text() == '{"step": 257}\n{"step": 258}\n'
    assert tl.repair_tail(p)["dropped_bytes"] == 0                       # idempotent


def test_repair_tail_keeps_a_whole_log_and_a_missing_one(tmp_path):
    p = tmp_path / "train_log.jsonl"
    assert tl.repair_tail(p)["dropped_bytes"] == 0 and not p.exists()
    p.write_text('{"step": 257}\n')
    assert tl.repair_tail(p)["dropped_bytes"] == 0 and p.read_text() == '{"step": 257}\n'
    p.write_text("")
    assert tl.repair_tail(p)["dropped_bytes"] == 0


def test_repair_tail_with_no_complete_line(tmp_path):
    p = tmp_path / "train_log.jsonl"
    p.write_text('{"segm')
    assert tl.repair_tail(p)["dropped_bytes"] == 6 and p.read_text() == ""


def test_repair_tail_refuses_a_complete_line_that_does_not_parse(tmp_path):
    p = tmp_path / "train_log.jsonl"
    p.write_text('{"step": 257}\n{"step": 25{"segment": 1}\n')
    with pytest.raises(tl.TrainLogRefused):
        tl.repair_tail(p)


def test_resume_names_its_arm_and_code():
    code = {"c8ps1i_train": "abc"}
    r0 = tl.resume_body("BKd158w6_3", code, step=300, losses=[1.0])
    tl.check_resume(r0, "BKd158w6_3", code)
    with pytest.raises(tl.TrainLogRefused):
        tl.check_resume(r0, "BKd158w5_3", code)
    with pytest.raises(tl.TrainLogRefused):
        tl.check_resume(r0, "BKd158w6_3", {"c8ps1i_train": "abd"})
    with pytest.raises(tl.TrainLogRefused):
        tl.check_resume({"step": 300, "code": code}, "BKd158w6_3", code)   # an old state: no arm
    with pytest.raises(TypeError):
        tl.resume_body("BKd158w6_3", code, arm="x")
