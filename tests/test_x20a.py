"""X20a (`trackC_writeup/x20a.py`): the re-read share, the identity, the planted writes and the label tables."""
import numpy as np
import pytest

from trackC_writeup import x20a as x

pytestmark = pytest.mark.deps  # imports x19p_nn's helpers and core.records


def _head(rng, d=96, k=8):
    return rng.standard_normal((d, k)), rng.standard_normal((k, d))


def test_omega_matches_the_dense_projection():
    rng = np.random.default_rng(0)
    O, V = _head(rng)
    M = O @ V
    Qr, _ = np.linalg.qr(V.T)
    dense = np.sum((Qr @ Qr.T @ M) ** 2) / np.sum(M ** 2)
    assert x.omega(O, V) == pytest.approx(dense, rel=1e-10)


def test_identity_and_phi_from_the_dense_map():
    rng = np.random.default_rng(1)
    O, V = _head(rng)
    m = x.head_metrics(O, V)
    M = O @ V
    assert m["phi"] == pytest.approx(np.sum((0.5 * (M - M.T)) ** 2) / np.sum(M ** 2), rel=1e-10)
    assert m["ident"] < 1e-10


@pytest.mark.parametrize("t", [0.0, 0.05, 0.3, 0.8, 1.0])
def test_planted_writes_read_their_plant(t):
    rng = np.random.default_rng(2)
    O, V = _head(rng)
    Op = x.planted_O(O, V, rng, t)
    assert x.omega(Op, V) == pytest.approx(t, abs=1e-10)
    assert np.allclose(np.sort(np.linalg.svd(Op, compute_uv=False)), np.sort(np.linalg.svd(O, compute_uv=False))) \
        or 0 < t < 1                                       # a mix rescales the two halves
    if t == 0.0:
        assert x.head_metrics(Op, V)["eta"] > 0.99         # read ⟂ write: nilpotent


def test_null_write_sits_near_chance():
    rng = np.random.default_rng(3)
    d, k = 512, 32
    O, V = _head(rng, d, k)
    om = [x.omega(x.planted_O(O, V, rng), V) for _ in range(40)]
    assert abs(np.median(om) - k / d) < 0.02
    assert abs(x.omega_sub(O, V) - k / d) < 0.03


def test_label_tables():
    assert x.label_omega(0.05, 0.19) == "transport between subspaces"
    assert x.label_omega(0.5, 0.9) == "mostly re-read"
    assert x.label_omega(0.1, 0.3) == "partial"
    assert x.label_delta(0.06, 0.2) == "built toward re-read"
    assert x.label_delta(-0.3, -0.06) == "built away"
    assert x.label_delta(-0.04, 0.04) == "as at init"
    assert x.label_delta(-0.04, 0.2) == "not separated"
    assert x.label_rho(0.15, 0.3) == "rotation present" and x.label_rho(0.14, 0.3) == "small"
    assert x.reading_of("small", "transport between subspaces", "as at init") == \
        "the antisymmetric part is not rotation; it is transport between subspaces, as at init"
