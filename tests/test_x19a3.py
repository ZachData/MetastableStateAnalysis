"""X19a‴'s statistics (`trackC_writeup/x19a3.py`): the slope, the shape rule and the across-seed reading, planted."""
import numpy as np
import pytest

from trackC_writeup import x19a3 as x

pytestmark = pytest.mark.pure
VAR = np.geomspace(0.076, 0.021, 10)


def test_slopes_flat_and_linear():
    a = np.full((3, 2, 10), -0.14)
    assert np.allclose(x.slopes(a, np.broadcast_to(VAR, a.shape)), 0)
    lin = -0.05 * np.log(VAR) + 0.1
    assert np.allclose(x.slopes(lin[None], VAR[None]), -0.05)


def _cell(b_real, b_span=0.0, b_var=-0.05, n=60, sd=0.005, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda m: m + sd * rng.standard_normal((n, 7))     # noqa: E731
    return np.zeros((n, 7)), f(b_real), f(b_span), f(b_var)


@pytest.mark.parametrize("b_real, label", [(-0.005, x.SPAN), (-0.045, x.VARIANCE), (-0.025, x.UNCLEAR)])
def test_shape_rule_labels(b_real, label):
    r = x.shape_rule(*_cell(b_real), np.random.default_rng(1))
    assert r["label"] == label


def test_shape_rule_not_targeted_and_refused():
    p1, br, bs, bv = _cell(-0.01)
    assert x.shape_rule(np.full_like(p1, 0.5), br, bs, bv, np.random.default_rng(1))["label"] == x.NOT_TARGETED
    p1, br, bs, bv = _cell(-0.01, b_span=0.0, b_var=0.0)
    assert x.shape_rule(p1, br, bs, bv, np.random.default_rng(1))["label"] == x.REFUSED


def test_reading_majority_and_too_few():
    S, V, U = x.SPAN, x.VARIANCE, x.UNCLEAR
    assert x.reading({i: S for i in range(7)} | {7: U, 8: V, 9: x.REFUSED}) == S          # 7 of 9 read
    assert x.reading({i: S for i in range(5)} | {5: U, 6: V, 7: V}) == "mixed"           # 5 of 8 < 2/3
    assert x.reading({0: S, 1: S, 2: S, 3: S, 4: x.NOT_TARGETED, 5: x.REFUSED}) == "too few"
    assert x.reading({i: V for i in range(6)}) == V


def test_plants_place_at_their_ends_on_synthetic_directions():
    """The two plants built as in `plant_parts`, on a planted spectrum: the span plant's slope ≈ 0, the variance
    plant's < 0, and a planted real equal to either reads its own label."""
    from trackC_writeup import x19p_pc as xp
    rng = np.random.default_rng(3)
    d, n_tok = 512, 200
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    sv = 3.0 * np.exp(-0.07 * np.arange(d))          # ln var over PCs 1–10 spans 1.26, as the real cell's 1.29
    S, Vt = sv, Q.T
    P = Vt[:10].T
    var = np.broadcast_to((S[:10] ** 2) / (S ** 2).sum(), (40, 3, 10))
    Vr = rng.standard_normal((d, 50))
    Vr /= np.linalg.norm(Vr, axis=0)
    w = S ** 2
    cx = lambda U: Vt.T @ (w[:, None] * (Vt @ U)) / np.sqrt((w ** 2).sum())   # noqa: E731

    def parts(draw):
        sp, spr, va, var_r = [], [], [], []
        for h in range(40):
            A, B = xp.gaussian_head(d, 32, np.random.default_rng([draw, h]))
            yP, yR = A @ (B @ P), A @ (B @ Vr)
            sp.append([xp.cos_parts(P, P, yP)] * 3)
            spr.append([xp.cos_parts(Vr, P @ (P.T @ Vr), yR)] * 3)
            va.append([xp.cos_parts(P, cx(P), yP)] * 3)
            var_r.append([xp.cos_parts(Vr, cx(Vr), yR)] * 3)
        return {"span": (np.array(sp), np.array(spr)), "var": (np.array(va), np.array(var_r))}
    refs, fake = parts(0), parts(1)
    for kind, lab in (("span", x.SPAN), ("var", x.VARIANCE)):
        a_pc, p_pc, _ = x.plant_a(*fake[kind], -0.3)
        r = x.read_seed("synthetic", a_pc, p_pc, var, refs, np.random.default_rng(4))
        assert r["label"] == lab, (kind, r)
    assert n_tok
