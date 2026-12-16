"""C8′ (s3p)'s reader (`trackC_writeup/c8ps3p.py`): the design's wording table on planted values, the summary's
paired quantities, and the runs it reads."""
import numpy as np
import pytest

from trackC_writeup import c8ps3p as r

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("Sa,Sl,want", [
    (0.4, 5.0, r.ATTN), (5.0, 0.4, r.MLP), (0.2, 0.3, r.EITHER), (4.0, 4.0, r.NEITHER),
    (1.5, 0.1, r.GRADED), (0.5, 2.5, r.ATTN), (2.5, 0.5, r.MLP), (0.51, 2.5, r.GRADED), (2.49, 2.6, r.GRADED)])
def test_describe_on_planted_values(Sa, Sl, want):
    assert r.describe(Sa, Sl) == want


def test_summarise_planted_mlp_carries():
    rng = np.random.default_rng(0)
    n = 256
    sE = rng.normal(5.0, 1.0, n)
    sM = rng.normal(0.31, 0.3, n)
    sl = rng.normal(0.31, 0.3, n)                           # the MLPs' swap alone removes it, as the whole m's
    sa = sE + rng.normal(0.0, 0.3, n)                       # attention's swap alone keeps E's excess
    s = r.summarise(sa, sl, sE, sM)
    assert s["wording"] == r.MLP and s["same_at_every_corner"]
    assert s["paired"]["a_minus_l"]["ci"][0] > 0
    assert s["nearer_S_M"] == "S_l"
    assert s["S_l_over_S_E"] == pytest.approx(s["S_l"] / s["S_E"])


def test_summarise_planted_null_reads_neither():
    rng = np.random.default_rng(2)
    n = 256
    sE = rng.normal(5.0, 1.0, n)
    s = r.summarise(sE + rng.normal(0, .3, n), sE + rng.normal(0, .3, n), sE, rng.normal(.31, .3, n))
    assert s["wording"] == r.NEITHER
    assert s["paired"]["a_minus_l"]["ci"][0] < 0 < s["paired"]["a_minus_l"]["ci"][1]


def test_summarise_refuses_shapes():
    with pytest.raises(r.C8ps3pRefused):
        r.summarise([1.0, 2.0], [1.0], [1.0, 2.0], [1.0, 2.0])
    with pytest.raises(r.C8ps3pRefused):
        r.summarise([], [], [], [])


def test_runs_paths_and_pins():
    assert r.RUNS == ("XMa_3", "XMa0_3", "XMl_3", "XMl0_3")
    assert all(r.ROOTS[x] == r.tp.ROOT / x for x in r.RUNS)
    assert r.STATES == (288, 304, 320, 352)
    assert r.S3M_READ == ("trackC/c8p/2026-12-15-s3m/read.json", "f1e7573e2fbe")
    assert (r.CARRY, r.NONE) == (2.5, 0.5)
    assert r.OUT != r.cm.OUT


def test_check_binds_group_code_and_start():
    import inspect
    src = inspect.getsource(r.check)
    assert "check_a0_256(run)" in src and "tp.codes()" in src and "n_swapped" in src and "GROUP_COUNTS" in src


def _names(group):
    if group == "attn":
        return [f"gpt_neox.layers.{l}.attention.{k}.weight" for l in range(6) for k in ("query_key_value", "dense")]
    return [f"gpt_neox.layers.{l}.mlp.{k}.{w}" for l in range(6) for k in ("dense_h_to_4h", "dense_4h_to_h")
            for w in ("weight", "bias")]


def test_names_ok_binds_the_intervention_to_names():
    assert r.names_ok(_names("attn"), "attn") and r.names_ok(_names("mlp"), "mlp")
    assert not r.names_ok(_names("attn"), "mlp")
    assert not r.names_ok(_names("attn")[:-1] + _names("attn")[:1], "attn")       # one name twice
    assert not r.names_ok(_names("attn")[:-1], "attn") and not r.names_ok(None, "attn")
    assert len(r.group_helper_sha()) == 12
