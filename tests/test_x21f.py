"""X20f (thread X21): the pure parts of `trackC_writeup/x21f.py`."""
import numpy as np
import pytest

from trackC_writeup import x21f as xf

pytestmark = pytest.mark.pure


def _frame(rng, d=24, k=3):
    from trackS_subspace.s2 import head_frame
    return head_frame(rng.standard_normal((d, k)), rng.standard_normal((k, d)), rng.uniform(0.5, 1.5, d))


def test_blocks_sum_and_orthogonality():
    f = _frame(np.random.default_rng(0))
    T, K_in = xf.blocks(f)
    assert np.allclose(T + K_in, f["K"])
    Ur = np.linalg.qr(f["Cq"])[0]
    assert np.allclose(Ur.T @ T, 0, atol=1e-12)                 # the transport writes outside what the head reads


def test_known_answers_pass_on_a_frame():
    f = _frame(np.random.default_rng(1), d=80, k=8)
    T, K_in = xf.blocks(f)
    # K2's top-k uses k = 64 > rank here: every direction, share 1
    ka = xf.known_answers(f, T, K_in)
    assert all(v < 1e-10 for v in ka.values())


def test_share_isotropic_mean():
    rng = np.random.default_rng(2)
    d, k, r = 40, 5, 6
    U = xf.read_basis(rng.standard_normal((k, d)), np.ones(d))
    vals = []
    for _ in range(3000):
        Q = np.linalg.qr(xf.centre(rng.standard_normal((d, r))))[0]
        vals.append(xf.share(U, Q @ rng.standard_normal((r, r))))
    assert np.mean(vals) == pytest.approx(k / (d - 1), rel=0.05)


def test_gain_isotropic_mean_is_one():
    rng = np.random.default_rng(3)
    d, r = 30, 4
    A = rng.standard_normal((50, d))
    T = rng.standard_normal((r, r))
    g = [xf.gain(A, np.linalg.qr(xf.centre(rng.standard_normal((d, r))))[0] @ T) for _ in range(4000)]
    assert np.mean(g) == pytest.approx(1.0, rel=0.05)


def test_read_basis_is_centred_and_orthonormal():
    rng = np.random.default_rng(4)
    U = xf.read_basis(rng.standard_normal((3, 12)), rng.uniform(0.5, 2, 12))
    assert np.allclose(U.T @ U, np.eye(3))
    assert np.allclose(U.sum(0), 0, atol=1e-12)


def test_member_reading_and_outcome():
    ex = {"value": 0.5, "key": 0.2, "query": -0.1, "mlp": 0.0, "unembed": 0.1}
    assert xf.member_reading(ex, {"value": 2, "key": 0, "query": 0, "mlp": 0, "unembed": 0}) == "routed to value"
    assert xf.member_reading(ex, {"value": 0, "key": 3, "query": 0, "mlp": 0, "unembed": 0}) == \
        "not routed beyond a random write"
    assert xf.outcome(["routed to value"] * 3 + ["routed to key"]) == "routed to value"
    assert xf.outcome(["routed to value"] * 2 + ["routed to key"] * 2) == "mixed"
