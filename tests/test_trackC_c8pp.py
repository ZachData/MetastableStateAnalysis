"""C8′ (p)'s rule (`design-C8pp.md`, `c8pp_rules.py`): S sums the four offsets, a step is up only past
the run-noise bar, the two labels follow their tables, and a failed check words nothing."""
import numpy as np
import pytest

from trackC_writeup import c8pp_rules as r

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

TAUS = r.TAUS


def _E(levels, n=64, seed=0, noise=0.3):
    """Excess arrays per arm: each item's four offsets sum to about the arm's level."""
    g = np.random.default_rng(seed)
    out = {}
    for a, lv in zip(r.ARMS, levels):
        base = np.full((n, 4), lv / 4.0) + g.normal(0, noise, (n, 4))
        out[a] = {k: base * (1.0 if k != "0.0003" else 0.7) for k in TAUS}
    return out


def test_s_sums_offsets():
    E = _E([0.5, 1.0, 2.0, 3.0], noise=0.0)
    assert np.allclose(r.s_of(E, "BKd146_3", "9.61e-05"), 1.0)


@pytest.mark.parametrize("levels,onset,top", [
    ([0.5, 1.4, 2.3, 3.2], r.GRADED, r.TOP_UP),
    ([0.5, 2.3, 2.3, 2.3], r.LOW, r.TOP_FLAT),
    ([0.5, 0.5, 2.3, 1.0], r.HIGH, r.TOP_DOWN),
    ([0.5, 0.55, 0.6, 0.6], r.NO_STEP, r.TOP_FLAT),
    ([2.0, 0.5, 2.3, 2.3], r.NOT_MONOTONE, r.TOP_FLAT),
])
def test_labels(levels, onset, top):
    res = r.read(_E(levels, noise=0.1), True, TAUS)
    assert res["pass"] and res["R_onset"] == onset and res["R_top"] == top


def test_bar_holds_a_separated_small_step_flat():
    res = r.read(_E([0.5, 0.65, 2.3, 2.45], noise=0.05), True, TAUS)
    assert res["steps"]["b"]["cell"] == r.A and res["steps"]["b"]["class"] == r.FLAT
    assert res["R_onset"] == r.HIGH and res["R_top"] == r.TOP_FLAT


def test_failed_check_words_nothing():
    res = r.read(_E([0.5, 1.4, 2.3, 3.2]), False, TAUS)
    assert not res["pass"] and res["R_onset"] == res["R_top"] == r.CHECK_FAILED
    E = _E([0.5, 1.4, 2.3, 0.0], noise=0.0)
    for k in TAUS:
        E["BKd158_3"][k][:, 0] = 0.0
    assert r.read(E, True, TAUS)["checks"]["checks"]["positive"] is False


def test_refuses_bad_input():
    E = _E([0.5, 1.4, 2.3, 3.2])
    with pytest.raises(r.C8ppRuleRefused):
        r.read({a: v for a, v in E.items() if a != "BKd158_3"}, True, TAUS)
    with pytest.raises(r.C8ppRuleRefused):
        r.read(E, True, TAUS[:2])
    E["BKM_3"] = {k: v[:, :3] for k, v in E["BKM_3"].items()}
    with pytest.raises(r.C8ppRuleRefused):
        r.read(E, True, TAUS)


def test_ladder_matches_trainer():
    from trackC_writeup import c8pp_train as tp
    f = dict(r.LADDER)
    assert all(f[a] == tp.FACTOR[a] for a in tp.ARMS) and set(r.NEW) == set(tp.ARMS)
    assert [c for _, c in r.LADDER] == sorted(c for _, c in r.LADDER)
