"""X19f's per-head algebra on constructed weights (no model, no data)."""
import numpy as np
import pytest

from core.pythia_weights import split_qkv_gptneox
from trackC_writeup import x19f

pytestmark = pytest.mark.pure


def _w(seed=0, H=4, dh=8, d=32):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((3 * H * dh, d)), rng.standard_normal((d, H * dh)), H, dh


def test_v_rows_match_the_split():
    qkv, dense, H, dh = _w()
    V = split_qkv_gptneox(qkv, num_heads=H, head_size=dh)["V"]
    for h in range(H):
        assert np.allclose(qkv[x19f.v_rows(h, dh)], V[h * dh:(h + 1) * dh], rtol=1e-6, atol=1e-6)   # the split returns float32


def test_grad_matches_difference_and_gradients():
    rng = np.random.default_rng(1)
    V, O = rng.standard_normal((8, 32)), rng.standard_normal((32, 8))
    dV, dO = rng.standard_normal((8, 32)), rng.standard_normal((32, 8))
    s = 1e-6
    fd = (x19f.rho_VO(V + s * dV, O + s * dO) - x19f.rho_VO(V - s * dV, O - s * dO)) / (2 * s)
    an = x19f.grad_rho_VO(V, O, dV, dO)
    assert abs(fd - an) < 1e-6 * max(1, abs(an))
    gV, gO = x19f.rho_grads(V, O)
    assert abs((gV * dV).sum() + (gO * dO).sum() - an) < 1e-10


def test_rho_of_minus_identity_core():
    rng = np.random.default_rng(2)
    O = np.linalg.qr(rng.standard_normal((32, 8)))[0]
    V = -2.0 * O.T
    assert abs(x19f.rho_VO(V, O) + 1) < 1e-12


def test_steepest_lowers_every_head():
    qkv, dense, H, dh = _w(3)
    W = {"gpt_neox.layers.0.attention.query_key_value.weight": qkv, "gpt_neox.layers.0.attention.dense.weight": dense}
    U = x19f.steepest(W, 1, H)
    g = x19f.g_all(W, U, 1, H)
    assert np.all(g < 0)
    neg = {k: -v for k, v in U.items()}
    assert np.allclose(x19f.g_all(W, neg, 1, H), -g)


def test_labels():
    r = np.linspace(-1, 1, 20)
    assert x19f.label_f1(-2, r) == "toward the turn"
    assert x19f.label_f1(2, r) == "away"
    assert x19f.label_f1(0, r) == "not separated"
    assert x19f.label_f2(0.3, 0.01).startswith("points")
    assert x19f.label_f2(0.3, 0.1) == "not aligned"
    assert x19f.label_f3(0.1, 0.2).startswith("the excess-carrying")
    assert x19f.label_f3(-0.2, -0.1) == "the other way"
    assert x19f.label_f3(-0.1, 0.1) == "no difference"


def test_an_opposite_f3_is_not_linked_not_no_difference():
    """CodeRabbit on #486: the frozen rule sends (f3) "the other way" to "not linked at 256"."""
    T = "toward the turn"
    assert x19f.reading_f(T, "the excess-carrying m pushes further toward the turn") == "one event"
    assert x19f.reading_f(T, "no difference").startswith("the step pushes toward the turn")
    assert x19f.reading_f(T, "the other way") == "not linked at 256"
    assert x19f.reading_f("not separated", "no difference") == "not linked at 256"


def test_vo_norm_ignores_q_and_k():
    """Blocked 240 (a): g is divided by U's norm on V and O only, so Q and K parts change nothing."""
    qkv, dense, H, dh = _w(5)
    W = {"gpt_neox.layers.0.attention.query_key_value.weight": qkv, "gpt_neox.layers.0.attention.dense.weight": dense}
    rng = np.random.default_rng(6)
    U = {k: rng.standard_normal(v.shape) for k, v in W.items()}
    U2 = {k: v.copy() for k, v in U.items()}
    q = "gpt_neox.layers.0.attention.query_key_value.weight"
    for h in range(H):
        U2[q][h * 3 * dh: h * 3 * dh + 2 * dh] *= 7.0          # the head's Q and K rows only
    assert np.isclose(x19f.vo_sq_norm(U, 1, H), x19f.vo_sq_norm(U2, 1, H))
    assert np.allclose(x19f.g_all(W, U, 1, H), x19f.g_all(W, U2, 1, H))
    vo = sum(float((U[q][x19f.v_rows(h, dh)] ** 2).sum()) for h in range(H)) + float((U[
        "gpt_neox.layers.0.attention.dense.weight"] ** 2).sum())
    assert np.isclose(x19f.vo_sq_norm(U, 1, H), vo)


def test_label_f1_reads_the_quantiles_not_the_extremes():
    r = np.linspace(-1, 1, 201)                               # 2.5 % / 97.5 % quantiles at ±0.95
    assert x19f.label_f1(-0.97, r) == "toward the turn"       # inside the extremes, outside the quantile
    assert x19f.label_f1(0.97, r) == "away"
    assert x19f.label_f1(0.9, r) == "not separated"
