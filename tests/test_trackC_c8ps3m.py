"""C8′ (s3m)'s reader (`trackC_writeup/c8ps3m.py`): the design's wording table on planted values, the summary's
paired quantities, and the pinned (s3v) input."""
import numpy as np
import pytest

from trackC_writeup import c8ps3m as r

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("SM,SV,want", [
    (0.4, 5.0, r.FIRST_M), (5.0, 0.4, r.SECOND_V), (0.2, 0.3, r.EACH), (4.0, 4.0, r.INTERACTION),
    (1.5, 0.1, r.GRADED), (0.5, 2.5, r.FIRST_M), (2.5, 0.5, r.SECOND_V), (0.51, 2.5, r.GRADED)])
def test_describe_on_planted_values(SM, SV, want):
    assert r.describe(SM, SV) == want


def test_summarise_planted_first_moment():
    rng = np.random.default_rng(0)
    n = 256
    sE = rng.normal(5.0, 1.0, n)
    sA = rng.normal(0.46, 0.5, n)
    sM = rng.normal(0.3, 0.3, n)
    sV = sE + rng.normal(0.0, 0.3, n) - 0.0                # v swapped alone: E's excess, paired noise only
    sV = sV - (sV - sE).mean()                              # planted: no shift against E
    s = r.summarise(sM, sV, sE, sA)
    assert s["wording"] == r.FIRST_M and s["same_at_every_corner"]
    assert s["paired"]["M_minus_V"]["ci"][1] < 0
    assert s["paired"]["V_minus_E"]["ci"][0] < 0 < s["paired"]["V_minus_E"]["ci"][1]
    assert s["S_M_over_S_E"] == pytest.approx(s["S_M"] / s["S_E"])
    assert s["additive"]["S_E_plus_S_A"] == pytest.approx(sE.mean() + sA.mean())


def test_summarise_graded_carries_ratio_cis_and_nearer_sa():
    rng = np.random.default_rng(1)
    n = 256
    sE = rng.normal(5.0, 1.0, n)
    sA = 0.2 * sE + rng.normal(0, 0.05, n)
    sM, sV = 0.6 * sE + rng.normal(0, 0.05, n), 0.3 * sE + rng.normal(0, 0.05, n)
    s = r.summarise(sM, sV, sE, sA)
    assert s["wording"] == r.describe(s["S_M"], s["S_V"])
    lo, hi = s["ci_S_M_over_S_E"]
    assert lo < s["S_M_over_S_E"] < hi and 0.55 < lo and hi < 0.65
    assert s["ci_S_V_over_S_E"][0] < 0.3 < s["ci_S_V_over_S_E"][1]
    assert s["nearer_S_A"] == "S_V"
    assert r.summarise(sE, sE, sE, sE)["nearer_S_A"] == "tie"


def test_ratio_ci_undefined_when_a_draw_has_no_excess():
    idx = np.array([[0, 1], [1, 1]])
    assert r.ratio_ci([1.0, 2.0], [1.0, 0.0], idx) is None


def test_summarise_refuses_shapes():
    with pytest.raises(r.C8ps3mRefused):
        r.summarise([1.0, 2.0], [1.0], [1.0, 2.0], [1.0, 2.0])
    with pytest.raises(r.C8ps3mRefused):
        r.summarise([], [], [], [])


def test_runs_and_paths_are_the_trainers():
    assert r.RUNS == ("XM_3", "XM0_3", "XV_3", "XV0_3")
    assert all(r.ROOTS[x] == r.tm.ROOT / x for x in r.RUNS)
    assert r.STATES == (288, 304, 320, 352)
    assert r.S3V_READ[0].endswith("2026-12-09-s3v/read.json") and len(r.S3V_READ[1]) == 12
    assert (r.CARRY, r.NONE) == (2.5, 0.5)


def test_same_tensors_bit_equal_and_refusals():
    a = {"w": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.ones(3, np.float32)}
    assert r.same_tensors(a, {k: v.copy() for k, v in a.items()}, "x")["n_tensors"] == 2
    off = {k: v.copy() for k, v in a.items()}
    off["w"][0, 0] = np.nextafter(off["w"][0, 0], np.float32(1))
    for got in (off, {"w": a["w"]}, {"w": a["w"].astype(np.float64), "b": a["b"]}):
        with pytest.raises(r.C8ps3mRefused):
            r.same_tensors(a, got, "x")
    with pytest.raises(r.C8ps3mRefused):
        r.same_tensors({}, {}, "x")


def test_check_calls_the_independent_start_check():
    import inspect
    assert "check_a0_256(run)" in inspect.getsource(r.check)


def test_bars_equal_s3v_at_its_S_E():
    from trackC_writeup import c8ps3v as rv
    assert r.CARRY == pytest.approx(rv.CARRY_F * 5.0) and r.NONE == pytest.approx(rv.NONE_F * 5.0)
