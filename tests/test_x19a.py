"""X19a's statistics on constructed inputs (no model, no data)."""
import numpy as np
import pytest

from trackC_writeup import x19a

pytestmark = pytest.mark.pure


def _Q(d=64, k=8, seed=0):
    return np.linalg.qr(np.random.default_rng(seed).standard_normal((d, k)))[0]


def test_rho_minus_projector_is_minus_one():
    Q = _Q()
    assert abs(x19a.rho(-3.0 * Q @ Q.T, Q) + 1) < 1e-12
    assert abs(x19a.rho(2.0 * Q @ Q.T, Q) - 1) < 1e-12


def test_rho_half_energy():
    rng = np.random.default_rng(1)
    d, k = 256, 16
    Q = _Q(d, k, 2)
    N = rng.standard_normal((d, d))
    N *= np.sqrt(k) / np.linalg.norm(N)
    assert abs(x19a.rho(-Q @ Q.T + N, Q) + np.sqrt(0.5)) < 0.02


def test_rho_factored_equals_trace_form():
    rng = np.random.default_rng(3)
    O, V = rng.standard_normal((32, 4)), rng.standard_normal((4, 32))
    Q = np.linalg.qr(O)[0]
    M = O @ V
    want = np.trace(M) / (2 * np.linalg.norm(M))
    assert abs(x19a.rho(M, Q) - want) < 1e-12


def test_bunching_and_im():
    assert abs(x19a.bunching(np.array([-2.0, -2.0, -2.0])) - 1) < 1e-12
    assert x19a.bunching(np.array([1.0, -1.0])) < 1e-12
    assert abs(x19a.im_share(np.array([1j, -1j])) - 1) < 1e-12


def test_cosine_write_and_p():
    d = 50
    u = np.zeros((d, 1)); u[0] = 1
    A, B = -u, u.T
    assert abs(x19a.cosine_write(A, B, u)[0] + 1) < 1e-12
    V = x19a.directions(d, 100, 0)
    assert np.allclose(np.linalg.norm(V, axis=0), 1)
    assert np.allclose(V.mean(0), 0)
    a_v = x19a.cosine_write(A + 0.01, B, V)
    assert x19a.p_of(np.array([-1.0]), a_v)[0] == 0.0
    assert x19a.p_of(np.array([2.0]), a_v)[0] == 1.0


def test_norm_entropy_uniform_and_onehot():
    T = 20
    uni = np.tril(np.ones((T, T)))
    uni /= uni.sum(1, keepdims=True)
    one = np.zeros((T, T)); one[:, 0] = 1
    H = x19a.norm_entropy(np.stack([uni, one]), t_min=4)
    assert abs(H[0] - 1) < 1e-9 and abs(H[1]) < 1e-9


def test_within_layer_spearman_and_perm():
    rng = np.random.default_rng(4)
    S = rng.standard_normal((6, 16))
    assert abs(x19a.within_layer_spearman(S, S) - 1) < 1e-12
    # a layer offset alone gives no within-layer correlation
    R = rng.standard_normal((6, 16)) + np.arange(6)[:, None] * 10
    Sl = S + np.arange(6)[:, None] * 10
    r, p = x19a.perm_p(Sl, R, rng, 500)
    assert abs(r) < 0.3 and p > 0.01
    r, p = x19a.perm_p(S, S + 0.3 * rng.standard_normal(S.shape), rng, 500)
    assert r > 0.8 and p < 0.01


def test_labels():
    assert x19a.label_rho(-0.8, -0.6) == "projector-shaped"
    assert x19a.label_rho(-0.2, 0.1) == "spread"
    assert x19a.label_rho(-0.45, -0.3) == "partial"
    assert x19a.label_rho(-0.6, -0.3) == "not separated"
    assert x19a.label_p(0.01, 0.08) == "targets the shared component"
    assert x19a.label_p(0.3, 0.6) == "no more than a random direction"
    assert x19a.label_p(0.6, 0.7) == "no more than a random direction"
    assert x19a.label_p(0.05, 0.3) == "partial"
    assert x19a.label_track(0.2, 0.01) == "recovery tracks sharpening"
    assert x19a.label_track(0.2, 0.2) == "not tracked"
    assert x19a.label_track(-0.2, 0.01) == "not tracked"


def test_weights_sha_reads_contents(tmp_path):
    """CodeRabbit on #486, round 2: the gate binds to the checkpoint's bytes; equal E2 is only a cross-check."""
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 64)
    a = x19a.weights_sha(tmp_path)
    (tmp_path / "config.json").write_text('{"x": 1}')
    assert x19a.weights_sha(tmp_path) != a
    (tmp_path / "model.safetensors").unlink()
    with pytest.raises(x19a.Refused):
        x19a.weights_sha(tmp_path)
