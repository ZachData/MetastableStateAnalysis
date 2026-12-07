"""C8′ (p‴)'s rules (`design-C8pnull.md`): the late-step null, its bar, presence against it, R_ppp."""
import numpy as np
import pytest

from trackC_writeup import c8pnull_rules as rz

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

TAUS = list(rz.TAUS)
N = 64
LADDER = [a for a, _ in rz.LADDER]


def _counts(seed, shift_late=0.0, n=N):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 4, size=(n, len(rz.STATES)))
    out = {}
    for k in TAUS:
        c = base.copy()
        if shift_late:
            for s in rz.LATE_STEPS:
                j = rz.STATES.index(s)
                c[: int(n * shift_late), j] += 1
        out[k] = c
    return out


def _S(mean, n=N, seed=0, spread=0.1):
    rng = np.random.default_rng(seed)
    v = mean + spread * rng.standard_normal(n)
    return {k: v.tolist() for k in TAUS}


def _S_all(late=(0.0, 0.0, 0.0), early=5.0):
    S = {a: _S(m, seed=i) for i, (a, m) in enumerate(zip(LADDER, late))}
    S[rz.EARLY_MATCH] = _S(early, seed=9)
    return S


EARLY = {"BKM_3": _S(0.5, seed=21)}


def test_null_sum_is_late_steps_only():
    C3 = _counts(1)
    Cb = {k: v.copy() for k, v in C3.items()}
    j = rz.STATES.index(280)              # not a late step: must not enter N_L
    for k in TAUS:
        Cb[k][:, j] += 5
    assert np.all(rz.null_sum(Cb, C3, TAUS[0], rz.LATE_STEPS) == 0)
    j = rz.STATES.index(384)
    for k in TAUS:
        Cb[k][:, j] += 1
    assert np.all(rz.null_sum(Cb, C3, TAUS[0], rz.LATE_STEPS) == 1)


def test_bar_is_symmetric_in_the_pair():
    d = np.random.default_rng(3).standard_normal(200) + 0.2
    assert rz.bar_of(d)["bar"] == pytest.approx(rz.bar_of(-d)["bar"])
    assert rz.bar_of(d)["bar"] == pytest.approx(max(abs(x) for x in rz.bar_of(d)["ci"]))


def test_shape_refused():
    C3 = _counts(1)
    bad = {k: v[:, :6] for k, v in C3.items()}
    with pytest.raises(rz.C8pnullRuleRefused):
        rz.null_sum(bad, C3, TAUS[0], rz.LATE_STEPS)


def test_identical_rerun_row():
    C3 = _counts(1)
    res = rz.read(_S_all(), C3, {k: v.copy() for k, v in C3.items()}, True, True, TAUS, S_early=EARLY)
    assert res["identical"] and res["b_L"] == 0.0
    assert res["R_ppp"] == rz.IDENT and res["R_bar"] == rz.BAR_NOT


def test_flat_and_bar_rows():
    C3 = _counts(1)
    Cb = _counts(2)                       # an independent draw: a nonzero, roughly centred null
    res = rz.read(_S_all(late=(0.0, 0.0, 0.0)), Cb, C3, True, True, TAUS, S_early=EARLY)
    assert not res["identical"] and res["b_L"] > 0
    assert res["pass"] and res["R_ppp"] == rz.FLAT
    assert res["R_bar"] == (rz.BAR_UP if res["b_L"] > rz.BAR0 else rz.BAR_NOT)


def test_rows_on_planted_classes():
    assert rz.r_ppp(True, False, dict(zip(LADDER, [rz.ABSENT, rz.ABSENT, rz.PRESENT]))) == rz.ONLY170
    assert rz.r_ppp(True, False, dict(zip(LADDER, [rz.ABSENT, rz.PRESENT, rz.PRESENT]))) == rz.P158
    assert rz.r_ppp(True, False, dict(zip(LADDER, [rz.ABSENT, rz.PRESENT, rz.ABSENT]))) == rz.P158
    assert rz.r_ppp(True, False, dict(zip(LADDER, [rz.PRESENT, rz.ABSENT, rz.ABSENT]))) == rz.OTHER
    assert rz.r_ppp(True, False, dict(zip(LADDER, [rz.BELOW, rz.ABSENT, rz.ABSENT]))) == rz.OTHER
    assert rz.r_ppp(False, False, dict(zip(LADDER, [rz.ABSENT] * 3))) == rz.CHECK_FAILED
    assert rz.r_ppp(True, True, dict(zip(LADDER, [rz.PRESENT] * 3))) == rz.IDENT
    with pytest.raises(rz.C8pnullRuleRefused):
        rz.r_ppp(True, False, {"BKL_3": rz.ABSENT})


def test_presence_uses_the_late_bar():
    # a clear within-run excess of 0.5 is present against a small bar, absent against a large one
    s = _S(0.5, spread=0.05)
    assert rz.presence(s, 0.2, TAUS)["class"] == rz.PRESENT
    assert rz.presence(s, 0.6, TAUS)["class"] == rz.ABSENT


def test_planted_effect_through_read():
    C3 = _counts(1)
    Cb = _counts(2)
    res = rz.read(_S_all(late=(0.0, 0.0, 3.0)), Cb, C3, True, True, TAUS, S_early=EARLY)
    assert res["presence"]["BKLd170_3"]["class"] == rz.PRESENT
    assert res["R_ppp"] == rz.ONLY170
    # the other-twin beside is S − N_L
    o = res["beside"]["against_BK_3b"]["BKLd170_3"]["mean_at_bar"]
    nl = res["beside"]["N_L"][rz.BAR_TAU]["mean"]
    assert o == pytest.approx(np.mean(_S_all(late=(0.0, 0.0, 3.0))["BKLd170_3"][rz.BAR_TAU]) - nl)


def test_failed_checks_make_it_descriptive():
    C3, Cb = _counts(1), _counts(2)
    assert rz.read(_S_all(), Cb, C3, False, True, TAUS, S_early=EARLY)["R_ppp"] == rz.CHECK_FAILED
    # the positive control failing (early not present) fails the read
    res = rz.read(_S_all(early=0.0), Cb, C3, True, True, TAUS, S_early=EARLY)
    assert not res["pass"] and res["R_ppp"] == rz.CHECK_FAILED
    # BKL_3 present against 0.19 fails the known answer
    res = rz.read(_S_all(late=(1.0, 0.0, 0.0)), Cb, C3, True, True, TAUS, S_early=EARLY)
    assert not res["pass"]


def test_read_refuses_wrong_inputs():
    C3, Cb = _counts(1), _counts(2)
    with pytest.raises(rz.C8pnullRuleRefused):
        rz.read(_S_all(), Cb, C3, True, True, TAUS[:2], S_early=EARLY)
    S = _S_all()
    S.pop("BKLd158_3")
    with pytest.raises(rz.C8pnullRuleRefused):
        rz.read(S, Cb, C3, True, True, TAUS, S_early=EARLY)
    with pytest.raises(rz.C8pnullRuleRefused):
        rz.read(_S_all(), _counts(2, n=N - 1), C3, True, True, TAUS, S_early=EARLY)


def test_early_arms_beside():
    C3, Cb = _counts(1), _counts(2)
    res = rz.read(_S_all(), Cb, C3, True, True, TAUS, S_early={"X": _S(5.0), "Y": _S(0.0)})
    with pytest.raises(rz.C8pnullRuleRefused):
        rz.read(_S_all(), Cb, C3, True, True, TAUS)
    e = res["beside"]["early_arms_vs_b_E"]
    assert e["X"]["class"] == rz.PRESENT and e["Y"]["class"] == rz.ABSENT
