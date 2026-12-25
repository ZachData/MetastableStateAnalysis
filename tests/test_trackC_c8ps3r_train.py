"""C8′ (s3r)'s trainer (`trackC_writeup/c8ps3r_train.py`): the table, the flipped-swap mix and its check, the F256 swap,
the sources per run, and the guards the loop keeps."""
import copy

import pytest

from trackC_writeup import c8ps3r_train as tr

pytestmark = pytest.mark.deps  # torch optimisers in the mix tests


def test_rates_saves_table_and_sources():
    assert tr.RUNS == {"XMf_3": ("mlp", "flip"), "XMF_3": ("mlp", "f256")}
    for run in tr.RUNS:
        assert tr.rate(run, 257) == 1.58 and tr.rate(run, 272) == 1.58
        assert tr.rate(run, 273) == 1.0 and tr.rate(run, 352) == 1.0
        for s in (256, 353):
            with pytest.raises(tr.C8ps3rTrainRefused):
                tr.rate(run, s)
        assert tr.saves(run) == (272, 280, 288, 304, 320, 336, 352)
    with pytest.raises(tr.C8ps3rTrainRefused):
        tr.rate("XMr_3", 260)
    assert tr.source_of("XMf_3") == (tr.FOREIGN, "9ba935b612d2")
    assert tr.source_of("XMF_3") == (tr.F256, "1b50632026ff") and tr.F256.name == "state256.pt"
    assert tr.OWN_SHA == "2f00c06adeb6"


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


def test_mix_flip_is_the_swap_reflected_on_its_group_only():
    import torch
    _, o1 = _tiny(1)
    _, o2 = _tiny(2)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o2.state_dict())
    out = tr.mix_flip(own, foreign, GROUPS, "mlp")
    for i, st in out["state"].items():
        assert torch.equal(st["exp_avg_sq"], own["state"][i]["exp_avg_sq"])
        if GROUPS[i] != "mlp":
            assert torch.equal(st["exp_avg"], own["state"][i]["exp_avg"])
        else:
            o, f = own["state"][i]["exp_avg"], foreign["state"][i]["exp_avg"]
            assert torch.allclose(st["exp_avg"], 2 * o - f, atol=1e-7)
    ds = tr.tq.delta_stats(own, foreign, out, GROUPS, "mlp")
    assert ds["n"] == 1 and all(abs(r - 1) < 1e-6 for r in ds["size_ratio"])
    assert all(abs(c + 1) < 1e-6 for c in ds["cos_with_swap"])
    assert own["state"][2]["exp_avg"] is not out["state"][2]["exp_avg"]          # the source is not mutated
    with pytest.raises(tr.C8ps3rTrainRefused):
        tr.mix_flip(own, foreign, GROUPS, "embed")


def test_check_mix_flip_passes_and_refuses_the_swap_a_weight_and_a_step():
    import torch
    m1, o1 = _tiny(1)
    _, o2 = _tiny(2)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o2.state_dict())
    w_src = copy.deepcopy(m1.state_dict())
    o1.load_state_dict(tr.mix(own, foreign, GROUPS, "XMf_3"))
    r = tr.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMf_3", step=4)
    assert r["mode"] == "flip" and r["n_swapped"] == 1 and r["delta"]["n"] == 1
    with pytest.raises(tr.C8ps3rTrainRefused):
        tr.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMf_3", step=5)
    o1.load_state_dict(tr.tp.mix_group(own, foreign, GROUPS, "mlp"))              # the swap, not the flip
    with pytest.raises(tr.C8ps3rTrainRefused):
        tr.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMf_3", step=4)
    o1.load_state_dict(tr.mix(own, foreign, GROUPS, "XMf_3"))
    with torch.no_grad():
        next(m1.parameters()).view(-1)[0] += 1e-3
    with pytest.raises(tr.C8ps3rTrainRefused):
        tr.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMf_3", step=4)


def test_check_mix_f256_is_the_group_swap():
    m1, o1 = _tiny(1)
    _, o3 = _tiny(3)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o3.state_dict())
    w_src = copy.deepcopy(m1.state_dict())
    o1.load_state_dict(tr.mix(own, foreign, GROUPS, "XMF_3"))
    r = tr.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMF_3", step=4)
    assert r["mode"] == "f256" and r["foreign_group"] == "mlp" and r["n_swapped"] == 1
    o1.load_state_dict(tr.mix(own, foreign, GROUPS, "XMf_3"))                     # the flip, not the swap
    with pytest.raises(tr.tp.C8ps3pTrainRefused):
        tr.check_mix(m1, o1, w_src, own, foreign, GROUPS, "XMF_3", step=4)


def test_train_keeps_the_guards_and_binds_sources():
    import inspect
    src = inspect.getsource(tr.train)
    assert "tl.repair_tail(" in src and "tl.check_resume(" in src and "tl.resume_body(" in src
    assert "tg.refuse_if_marked(" in src and "tg.mark_done(" in src and "nt.first_bad(" in src
    assert "foreign_sha256" in src and "own_sha256" in src and "design-C8ps3r.md" in src
    st = inspect.getsource(tr._start_state)
    assert "check_source(" in st and "check_mix(" in st and "groups_of(" in st and "source_of(" in st
    assert tr.codes()["c8ps3q_train"] == tr.tq.code_sha() and tr.codes()["c8ps3p_train"] == tr.tp.code_sha()
