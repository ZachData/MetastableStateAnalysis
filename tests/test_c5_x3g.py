"""C5 X3g's pure pieces (`trackC_writeup/c5_x3g.py`): the draws, the spliced sequences, the frames, the rule."""

import numpy as np
import pytest

pytestmark = pytest.mark.deps

from trackA_force.a1a import V1
from trackC_writeup import c5_x3g as x


def test_draws_fixed_and_without_replacement():
    js = {p: np.arange(5 + k * 30) for k, p in enumerate(V1)}
    a, b = x.draws(js, 0), x.draws(js, 0)
    for p in V1:
        assert np.array_equal(a[p], b[p])
        assert len(set(a[p].tolist())) == len(js[p]) and a[p].max() < x.N_LIB
    c = x.draws(js, 1)
    assert any(not np.array_equal(a[p], c[p]) for p in V1)


def test_cross_seq_doses():
    A = np.arange(100, 120)
    B = np.arange(500, 520)
    j = 10
    assert np.array_equal(x.cross_seq(A, B, j, 0), A)                       # K2's planted null: A itself
    s1 = x.cross_seq(A, B, j, 1)
    assert s1[9] == B[9] and np.array_equal(s1[:9], A[:9]) and s1[j] == A[j]
    s4 = x.cross_seq(A, B, j, 4)
    assert np.array_equal(s4[6:10], B[6:10]) and np.array_equal(s4[:6], A[:6])
    s16 = x.cross_seq(A, B, j, 16)                                          # clipped at position 0
    assert np.array_equal(s16[:10], B[:10]) and s16[j] == A[j]
    sall = x.cross_seq(A, B, j, "all")
    assert np.array_equal(sall[:j], B[:j]) and s16[j] == sall[j] == A[j] and np.array_equal(sall[j + 1:], A[j + 1:])
    with pytest.raises(x.Refused):
        x.cross_seq(np.arange(30), np.arange(5), 20, "all")


def test_pair_G_frames():
    g = np.random.default_rng(0)
    UA = x.unit(g.standard_normal((12, 6)))
    i, j = np.array([1, 2, 3]), np.array([5, 7, 9])
    raw = x.pair_G(UA, i, UA[j])
    assert np.allclose(raw, (UA[i] * UA[j]).sum(1))
    m = UA.mean(0)
    C = x.unit(UA - m)                                                      # M1u's centred cloud (c2_aniso.centred)
    assert np.allclose(x.pair_G(UA, i, UA[j], m), (C[i] * C[j]).sum(1))
    # a cross member identical to the in-text member gives the in-text G in either frame
    assert np.array_equal(x.pair_G(UA, i, UA[j].copy(), m), x.pair_G(UA, i, UA[j], m))
    # the own-mean beside differs only through the second member's mean
    own = np.repeat(m[None], 3, 0)
    assert np.allclose(x.pair_G(UA, i, UA[j], m, own), x.pair_G(UA, i, UA[j], m))


def test_ratio_label_outcome():
    assert x.ratio(np.array([0.2, 0.4]), np.zeros(2)) is None
    assert x.ratio(np.array([0.3]), np.array([0.3])) == 1.0
    assert x.label(None) == "unavailable"
    assert x.label(1.25) == "generic" and x.label(0.8) == "generic"          # both boundaries "generic"
    assert x.label(1.2501) == "more" and x.label(0.7999) == "less"
    lab = lambda pat: {(s, st): pat[k] for k, s in enumerate(x.SEEDS) for st in x.READ_STEPS}
    assert x.outcome(lab(["more", "more", "less"])) == "more than baseline"
    assert x.outcome(lab(["less", "less", "generic"])) == "less than baseline"
    assert x.outcome(lab(["generic", "more", "less"])) == "mixed"
    mixed_steps = {(s, st): ("more" if st == 512 else "generic") for s in x.SEEDS for st in x.READ_STEPS}
    assert x.outcome(mixed_steps) == "mixed"                                # needs the same label at both steps


def test_frac_ci_over_prompts():
    rng = np.random.default_rng(0)
    pin = [np.ones(10), np.ones(5), np.zeros(8)]
    px = [np.zeros(10), np.zeros(5), np.ones(8)]
    r = x.frac_ci(pin, px, rng)
    assert r["fraction"] == pytest.approx(15 / 23)
    assert 0.0 <= r["ci"][0] <= r["fraction"] <= r["ci"][1] <= 1.0
