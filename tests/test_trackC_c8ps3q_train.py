"""C8′ (s3q)'s trainer (`trackC_writeup/c8ps3q_train.py`): the table, the random-δ mix (size, seed, group) and its
check, the "other" swap, and the guards the loop keeps."""
import copy

import pytest

from trackC_writeup import c8ps3q_train as tq

pytestmark = pytest.mark.deps  # torch optimisers in the mix tests


def test_rates_saves_and_table():
    assert tq.RUNS == {"XMr_3": ("mlp", "random"), "XMo_3": ("other", "swap")}
    for run in tq.RUNS:
        assert tq.rate(run, 257) == 1.58 and tq.rate(run, 272) == 1.58
        assert tq.rate(run, 273) == 1.0 and tq.rate(run, 352) == 1.0
        for s in (256, 353):
            with pytest.raises(tq.C8ps3qTrainRefused):
                tq.rate(run, s)
        assert tq.saves(run) == (272, 280, 288, 304, 320, 336, 352)
    with pytest.raises(tq.C8ps3qTrainRefused):
        tq.rate("XMl_3", 260)
    assert (tq.FOREIGN_SHA, tq.OWN_SHA, tq.SEED_DELTA) == ("9ba935b612d2", "2f00c06adeb6", 0)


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


def test_mix_random_changes_m_by_the_swaps_size_on_its_group_only():
    import torch
    _, o1 = _tiny(1)
    _, o2 = _tiny(2)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o2.state_dict())
    out = tq.mix_random(own, foreign, GROUPS, "mlp")
    again = tq.mix_random(own, foreign, GROUPS, "mlp")
    other_seed = tq.mix_random(own, foreign, GROUPS, "mlp", seed=1)
    for i, st in out["state"].items():
        assert torch.equal(st["exp_avg_sq"], own["state"][i]["exp_avg_sq"])
        assert torch.equal(st["exp_avg"], again["state"][i]["exp_avg"])          # deterministic in the seed
        if GROUPS[i] != "mlp":
            assert torch.equal(st["exp_avg"], own["state"][i]["exp_avg"])
        else:
            assert not torch.equal(st["exp_avg"], other_seed["state"][i]["exp_avg"])
            assert not torch.equal(st["exp_avg"], foreign["state"][i]["exp_avg"])
    ds = tq.delta_stats(own, foreign, out, GROUPS, "mlp")
    assert ds["n"] == 1 and all(abs(r - 1) < 1e-6 for r in ds["size_ratio"])
    assert own["state"][2]["exp_avg"] is not out["state"][2]["exp_avg"]          # the source is not mutated


def test_check_mix_random_passes_and_refuses_a_swap_a_weight_and_a_step():
    import torch
    m1, o1 = _tiny(1)
    _, o2 = _tiny(2)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o2.state_dict())
    w_src = copy.deepcopy(m1.state_dict())
    o1.load_state_dict(tq.mix(own, foreign, GROUPS, "XMr_3"))
    r = tq.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMr_3", step=4)
    assert r["mode"] == "random" and r["n_swapped"] == 1 and r["seed"] == 0 and r["delta"]["n"] == 1
    with pytest.raises(tq.C8ps3qTrainRefused):
        tq.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMr_3", step=5)
    o1.load_state_dict(tq.tp.mix_group(own, foreign, GROUPS, "mlp"))              # the swap, not the random change
    with pytest.raises(tq.C8ps3qTrainRefused):
        tq.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMr_3", step=4)
    o1.load_state_dict(tq.mix_random(own, foreign, GROUPS, "mlp", seed=1))        # another draw
    with pytest.raises(tq.C8ps3qTrainRefused):
        tq.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMr_3", step=4)
    o1.load_state_dict(tq.mix(own, foreign, GROUPS, "XMr_3"))
    with torch.no_grad():
        next(m1.parameters()).view(-1)[0] += 1e-3
    with pytest.raises(tq.C8ps3qTrainRefused):
        tq.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMr_3", step=4)


def test_check_mix_swap_on_other():
    m1, o1 = _tiny(1)
    _, o2 = _tiny(2)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o2.state_dict())
    w_src = copy.deepcopy(m1.state_dict())
    o1.load_state_dict(tq.mix(own, foreign, GROUPS, "XMo_3"))
    r = tq.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMo_3", step=4)
    assert r["mode"] == "swap" and r["foreign_group"] == "other" and r["n_swapped"] == 2
    with pytest.raises(tq.tp.C8ps3pTrainRefused):
        tq.check_mix(m1, o1, w_src, own, foreign, {0: "attn", 1: "mlp", 2: "other", 3: "other"}, "XMo_3", step=4)


def test_train_keeps_the_guards_and_binds_sources():
    import inspect
    src = inspect.getsource(tq.train)
    assert "tl.repair_tail(" in src and "tl.check_resume(" in src and "tl.resume_body(" in src
    assert "tg.refuse_if_marked(" in src and "tg.mark_done(" in src and "nt.first_bad(" in src
    assert "foreign_sha256" in src and "own_sha256" in src and "design-C8ps3q.md" in src
    st = inspect.getsource(tq._start_state)
    assert "check_source(" in st and "check_mix(" in st and "groups_of(" in st
    assert tq.codes()["c8ps3p_train"] == tq.tp.code_sha()
