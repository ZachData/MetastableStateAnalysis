"""C8′ (s3p)'s trainer (`trackC_writeup/c8ps3p_train.py`): the table, the one-group m mix and its check, the group
counts, and the guards the loop keeps."""
import copy

import pytest

from trackC_writeup import c8ps3p_train as tp

pytestmark = pytest.mark.deps  # torch optimisers in the mix tests


def test_rates_saves_and_table():
    for run, (group, hi) in tp.RUNS.items():
        assert group in ("attn", "mlp")
        assert tp.rate(run, 257) == (1.58 if hi else 1.0) and tp.rate(run, 272) == (1.58 if hi else 1.0)
        assert tp.rate(run, 273) == 1.0 and tp.rate(run, 352) == 1.0
        with pytest.raises(tp.C8ps3pTrainRefused):
            tp.rate(run, 256)
        with pytest.raises(tp.C8ps3pTrainRefused):
            tp.rate(run, 353)
        assert tp.saves(run) == ((272,) if hi else ()) + (280, 288, 304, 320, 336, 352)
    assert tp.CONTROL == {"XMa_3": "XMa0_3", "XMl_3": "XMl0_3"}
    assert all(tp.RUNS[a][0] == tp.RUNS[c][0] and tp.RUNS[a][1] and not tp.RUNS[c][1] for a, c in tp.CONTROL.items())
    assert (tp.FOREIGN_SHA, tp.OWN_SHA) == ("9ba935b612d2", "2f00c06adeb6")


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


GROUPS = {0: "attn", 1: "other", 2: "mlp", 3: "other"}


@pytest.mark.parametrize("group", ["attn", "mlp"])
def test_mix_group_swaps_m_on_its_group_only(group):
    import torch
    m1, o1 = _tiny(1)
    _, o2 = _tiny(2)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o2.state_dict())
    w_src = copy.deepcopy(m1.state_dict())
    o1.load_state_dict(tp.mix_group(own, foreign, GROUPS, group))
    r = tp.check_mix_group(m1, o1, w_src, own, foreign, GROUPS, group, step=4)
    assert r["n_swapped"] == 1 and r["opt_step"] == [4]
    for i, st in o1.state_dict()["state"].items():
        src = foreign if GROUPS[i] == group else own
        assert torch.equal(st["exp_avg"], src["state"][i]["exp_avg"])
        assert torch.equal(st["exp_avg_sq"], own["state"][i]["exp_avg_sq"])
    assert all(not torch.equal(own["state"][i]["exp_avg"], foreign["state"][i]["exp_avg"]) for i in own["state"])


def test_check_mix_group_refuses_the_wrong_group_a_weight_and_a_step():
    import torch
    m1, o1 = _tiny(1)
    _, o2 = _tiny(2)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o2.state_dict())
    w_src = copy.deepcopy(m1.state_dict())
    o1.load_state_dict(tp.mix_group(own, foreign, GROUPS, "attn"))
    with pytest.raises(tp.C8ps3pTrainRefused):
        tp.check_mix_group(m1, o1, w_src, own, foreign, GROUPS, "mlp", step=4)
    with pytest.raises(tp.C8ps3pTrainRefused):
        tp.check_mix_group(m1, o1, w_src, own, foreign, GROUPS, "attn", step=5)
    o1.load_state_dict(tp.mix_group(own, foreign, {i: "attn" for i in GROUPS}, "attn"))   # every m swapped
    with pytest.raises(tp.C8ps3pTrainRefused):
        tp.check_mix_group(m1, o1, w_src, own, foreign, GROUPS, "attn", step=4)
    o1.load_state_dict(tp.mix_group(own, foreign, GROUPS, "attn"))
    with torch.no_grad():
        next(m1.parameters()).view(-1)[0] += 1e-3
    with pytest.raises(tp.C8ps3pTrainRefused):
        tp.check_mix_group(m1, o1, w_src, own, foreign, GROUPS, "attn", step=4)


def test_groups_of_refuses_other_counts():
    names = [f"l{i}.attention.q.weight" for i in range(12)] + [f"l{i}.mlp.x" for i in range(24)] \
        + [f"emb{i}" for i in range(40)]
    from trackC_writeup import c8ps3f_beside as fb
    g = tp.groups_of(names, fb.group_of_name)
    assert sum(v == "attn" for v in g.values()) == 12
    with pytest.raises(tp.C8ps3pTrainRefused):
        tp.groups_of(names[1:], fb.group_of_name)
    with pytest.raises(tp.C8ps3pTrainRefused):
        tp.mix_group({"state": {0: {}}, "param_groups": []}, {"state": {0: {}}, "param_groups": []}, {0: "attn"}, "v")


def test_m_share_sums_to_one():
    _, o1 = _tiny(1)
    s = tp.m_share(o1.state_dict(), GROUPS)
    assert abs(sum(s.values()) - 1) < 1e-12 and s["attn"] > 0 and s["mlp"] > 0


def test_train_keeps_the_guards_and_binds_sources():
    import inspect
    src = inspect.getsource(tp.train)
    assert "tl.repair_tail(" in src and "tl.check_resume(" in src and "tl.resume_body(" in src
    assert "tg.refuse_if_marked(" in src and "tg.mark_done(" in src and "nt.first_bad(" in src
    assert "foreign_sha256" in src and "own_sha256" in src
    st = inspect.getsource(tp._start_state)
    assert "check_source(" in st and "check_mix_group(" in st and "groups_of(" in st
    assert tp.codes()["c8ps3m_train"] == tp.tm.code_sha()
