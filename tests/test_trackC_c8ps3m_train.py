"""C8′ (s3m)'s trainer (`trackC_writeup/c8ps3m_train.py`): the table, the one-moment mix and its check, the
sources' digests, and the guards the loop keeps."""
import copy

import pytest

from trackC_writeup import c8ps3m_train as tm

pytestmark = pytest.mark.deps  # torch optimisers in the mix tests


def test_rates_and_saves_match_the_design_table():
    for run, (half, hi) in tm.RUNS.items():
        assert half in ("m", "v")
        assert tm.rate(run, 257) == (1.58 if hi else 1.0) and tm.rate(run, 272) == (1.58 if hi else 1.0)
        assert tm.rate(run, 273) == 1.0 and tm.rate(run, 352) == 1.0
        with pytest.raises(tm.C8ps3mTrainRefused):
            tm.rate(run, 256)
        with pytest.raises(tm.C8ps3mTrainRefused):
            tm.rate(run, 353)
        want = ((272,) if hi else ()) + (280, 288, 304, 320, 336, 352)
        assert tm.saves(run) == want
    assert tm.CONTROL == {"XM_3": "XM0_3", "XV_3": "XV0_3"}
    assert tm.RUNS["XM_3"][0] == "m" and tm.RUNS["XV_3"][0] == "v"
    with pytest.raises(tm.C8ps3mTrainRefused):
        tm.rate("XA_3", 260)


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


@pytest.mark.parametrize("half", ["m", "v"])
def test_mix_takes_one_moment_and_check_mix_passes(half):
    import torch
    m1, o1 = _tiny(1)
    _, o2 = _tiny(2)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o2.state_dict())
    w_src = copy.deepcopy(m1.state_dict())
    mixed = tm.mix(own, foreign, half)
    o1.load_state_dict(mixed)
    r = tm.check_mix(m1, o1, w_src, own, foreign, half, step=4)
    assert r["moments_bit_equal"] and r["n_params"] == 4 and r["opt_step"] == [4]
    k, other = tm.HALF[half], tm.HALF["v" if half == "m" else "m"]
    for i, st in o1.state_dict()["state"].items():
        assert torch.equal(st[k], foreign["state"][i][k]) and torch.equal(st[other], own["state"][i][other])
        assert not torch.equal(st[k], own["state"][i][k])
    # the inputs are not modified
    assert all(not torch.equal(own["state"][i][k], foreign["state"][i][k]) for i in own["state"])


def test_check_mix_refuses_the_wrong_half_a_weight_and_a_step():
    import torch
    m1, o1 = _tiny(1)
    _, o2 = _tiny(2)
    own, foreign = copy.deepcopy(o1.state_dict()), copy.deepcopy(o2.state_dict())
    w_src = copy.deepcopy(m1.state_dict())
    o1.load_state_dict(tm.mix(own, foreign, "m"))
    with pytest.raises(tm.C8ps3mTrainRefused):
        tm.check_mix(m1, o1, w_src, own, foreign, "v", step=4)          # v was not swapped
    with pytest.raises(tm.C8ps3mTrainRefused):
        tm.check_mix(m1, o1, w_src, own, foreign, "m", step=5)          # the step is own's (4)
    with torch.no_grad():
        next(m1.parameters()).view(-1)[0] += 1e-3
    with pytest.raises(tm.C8ps3mTrainRefused):
        tm.check_mix(m1, o1, w_src, own, foreign, "m", step=4)


def test_mix_refuses_mismatched_states():
    import torch
    _, o1 = _tiny(1)
    m3 = torch.nn.Sequential(torch.nn.Linear(4, 3))
    o3 = torch.optim.AdamW(m3.parameters())
    m3(torch.randn(2, 4)).sum().backward()
    o3.step()
    with pytest.raises(tm.C8ps3mTrainRefused):
        tm.mix(o1.state_dict(), o3.state_dict(), "m")


def test_check_source_binds_the_digest(tmp_path):
    p = tmp_path / "s.pt"
    p.write_bytes(b"abc")
    sha = tm.file_sha(p)
    assert tm.check_source(p, sha[:12]) == sha
    with pytest.raises(tm.C8ps3mTrainRefused, match="sha256"):
        tm.check_source(p, "000000000000")


def test_train_keeps_the_guards_and_binds_sources():
    import inspect
    src = inspect.getsource(tm.train)
    assert "tl.repair_tail(" in src and "tl.check_resume(" in src and "tl.resume_body(" in src
    assert "tg.refuse_if_marked(" in src and "tg.mark_done(" in src and "nt.first_bad(" in src
    assert "foreign_sha256" in src and "own_sha256" in src
    st = inspect.getsource(tm._start_state)
    assert "check_source(" in st and "check_mix(" in st
    assert tm.codes()["c8ps3v_train"] == tm.tv.code_sha()
