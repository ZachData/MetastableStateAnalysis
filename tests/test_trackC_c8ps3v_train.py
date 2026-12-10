"""C8′ (s3v) (`design-C8ps3v.md`): the optimiser-state swap's trainer."""
import json

import pytest

from trackC_writeup import c8pn2_train as t3
from trackC_writeup import c8pppp_train as tq
from trackC_writeup import c8ps3v_train as tv

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_rates_match_the_design_table():
    for s in range(257, 353):
        assert tv.rate("XA_3", s) == (1.58 if s <= 272 else 1.0)
        assert tv.rate("XA0_3", s) == 1.0
    for s in range(289, 385):
        assert tv.rate("XB_3", s) == (1.58 if s <= 304 else 1.0)
        assert tv.rate("XB0_3", s) == 1.0
    assert [tv.rate("T288_3", s) for s in range(257, 289)] == [1.0] * 32
    for run, bad in (("XA_3", 256), ("XA_3", 353), ("XB_3", 288), ("XB_3", 385), ("T288_3", 289)):
        with pytest.raises(tv.C8ps3vTrainRefused):
            tv.rate(run, bad)


def test_windows_equal_the_reference_arms():
    """XA's window is BKd158_3's (257–272), XB's is BKLd158_3's (289–304), at the same factor."""
    assert tv.HIGH["XA_3"] == tuple(range(257, 273)) and tv.HIGH["XB_3"] == tuple(range(289, 305))
    for s in range(289, 385):
        assert tv.rate("XB_3", s) == tq.rate("BKLd158_3", s)
    assert tv.SEED_ORDER == t3.SEED_ORDER3 == tq.SEED_ORDER3 == 2


def test_saves_and_starts():
    assert tv.SAVES["XA_3"] == (272, 280, 288, 304, 320, 336, 352)
    assert tv.SAVES["XB_3"] == (304, 312, 320, 336, 352, 368, 384)
    assert tv.SAVES["XB0_3"] == (312, 320, 336, 352, 368, 384) and tv.SAVES["T288_3"] == (288,)
    # S's four states (offsets 32, 48, 64, 96) are saved by each arm and its control
    for run, st in (("XA_3", (288, 304, 320, 352)), ("XA0_3", (288, 304, 320, 352)),
                    ("XB_3", (320, 336, 352, 384)), ("XB0_3", (320, 336, 352, 384))):
        assert set(st) <= set(tv.SAVES[run])
    assert tv.START == {"T288_3": 256, "XA_3": 256, "XA0_3": 256, "XB_3": 288, "XB0_3": 288}
    assert tv.WEIGHTS["XA_3"] == tv.WEIGHTS["XA0_3"] == "A0_256" and tv.OPT["XA_3"] == tv.OPT["XA0_3"] == "T288"
    assert tv.WEIGHTS["XB_3"] == tv.WEIGHTS["XB0_3"] == "T288" and tv.OPT["XB_3"] == tv.OPT["XB0_3"] == "BK_256"


def _base_meta(tmp_path, **kw):
    m = {"init": ["A0", 256, "moments as B_K (c4pdf_bk._moments)"], "seed_order": 2, "factor": 1.0,
         "window": None, "until": 384, "perm_sha256": "f35f66d80f48", "n_micro": 512, "compile": True, **kw}
    d = tmp_path / "c8p" / "n2" / "BK_3"
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(m))


def test_check_recipe(tmp_path):
    _base_meta(tmp_path)
    r = tv.check_recipe("XB_3", tmp_path)
    assert r["recipe_of"] == "BK_3" and r["high"] == list(range(289, 305)) and r["factor"] == 1.58
    assert r["weights"] == "T288" and r["opt_state"] == "BK_256" and r["base_perm_sha256"] == "f35f66d80f48"
    assert tv.check_recipe("XA0_3", tmp_path)["factor"] == 1.0
    _base_meta(tmp_path, seed_order=1)
    with pytest.raises(tv.C8ps3vTrainRefused):
        tv.check_recipe("XA_3", tmp_path)
    _base_meta(tmp_path, factor=1.58, window=[257, 272])
    with pytest.raises(tv.C8ps3vTrainRefused):
        tv.check_recipe("XA_3", tmp_path)


def _tiny(seed):
    import torch
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    o = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95))
    for _ in range(3 + seed):
        o.zero_grad()
        m(torch.randn(5, 4)).pow(2).sum().backward()
        o.step()
    return m, o


def test_check_swap_passes_an_exact_swap_and_refuses_otherwise():
    import copy
    import torch
    m1, o1 = _tiny(1)
    m2, o2 = _tiny(2)
    w_src, o_src = copy.deepcopy(m1.state_dict()), copy.deepcopy(o2.state_dict())
    m2.load_state_dict(w_src)
    o1.load_state_dict(o_src)
    r = tv.check_swap(m2, o1, w_src, o_src)
    assert r["mv_bit_equal"] and r["n_mv"] == 8 and r["opt_step"] == [5]
    with torch.no_grad():                                  # a weight off by one ulp
        next(m2.parameters()).view(-1)[0] = torch.nextafter(next(m2.parameters()).view(-1)[0], torch.tensor(1.0))
    with pytest.raises(tv.C8ps3vTrainRefused):
        tv.check_swap(m2, o1, w_src, o_src)
    m2.load_state_dict(w_src)
    _, o3 = _tiny(3)                                       # another state: m, v and the step differ
    with pytest.raises(tv.C8ps3vTrainRefused):
        tv.check_swap(m2, o3, w_src, o_src)


def test_train_uses_both_guards_and_saves_the_whole_state():
    import inspect
    src = inspect.getsource(tv.train)
    assert "tl.repair_tail(" in src and "tl.check_resume(" in src and "tl.resume_body(" in src
    assert 'd / "state288.pt"' in src and "c8_trainlog" in tv.codes()
    assert "check_swap(" in inspect.getsource(tv._start_state)
