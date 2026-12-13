"""C5 M1x (`design-C5m1x.md`): the moment series, the refusals and the sentence's rule, on planted values."""
import numpy as np
import pytest

from trackC_writeup import c5_m1x as x

pytestmark = pytest.mark.deps


def test_moments_match_powers():
    rng = np.random.default_rng(0)
    U = rng.normal(size=(40, 16))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    G = U @ U.T
    want = [float(np.mean(G ** k)) for k in range(1, x.K + 1)]
    assert np.allclose(x.moments(G), want, rtol=1e-12, atol=1e-15)


def test_identical_tokens_have_unit_moments_and_centring_refuses():
    U = np.tile(np.array([[1.0, 0.0, 0.0]]), (8, 1))
    assert np.allclose(x.cloud_moments(U), 1.0)
    with pytest.raises(Exception):
        x.cloud_moments(x.c2_aniso.centred(U))          # no direction left to normalise


def test_centring_removes_a_common_vector_from_m1():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(200, 64))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    U = base + 3.0 * np.eye(64)[0]
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    raw1, cen1 = x.cloud_moments(U)[0], x.cloud_moments(x.c2_aniso.centred(U))[0]
    assert raw1 > 0.5 and cen1 < 1e-3


def _rec(**over):
    r = {"m_raw": np.full((25, x.K), 0.1).tolist(), "m_cen": np.full((25, x.K), 0.1).tolist(),
         "m_ln1": np.full((24, x.K), 0.1).tolist(), "seed": 0, "step": 0, "prompt": "p"}
    r.update(over)
    return r


def test_populated_refusals():
    x.check_populated(_rec())
    bad_shape = _rec(m_ln1=np.full((25, x.K), 0.1).tolist())
    nan = _rec(m_raw=np.full((25, x.K), np.nan).tolist())
    neg_even = np.full((25, x.K), 0.1)
    neg_even[3, 1] = -0.2                                # k = 2 negative
    big = np.full((25, x.K), 0.1)
    big[0, 0] = 1.5
    for r in (bad_shape, nan, _rec(m_cen=neg_even.tolist()), _rec(m_raw=big.tolist())):
        with pytest.raises(x.Refused):
            x.check_populated(r)


def _cells(shares, thin=()):
    return {i: ({"drops": 3, "thin": True} if i in thin else
                {"drops": 50, "thin": False, "median_share": {"1": s}}) for i, s in enumerate(shares)}


@pytest.mark.parametrize("shares,thin,label", [
    ([0.3] * 10, (), "β = 1 only"), ([0.3] * 8 + [0.6] * 2, (), "β = 1 only"),
    ([0.3] * 7 + [0.6] * 3, (), "mixed"), ([0.6] * 8 + [0.3] * 2, (), "holds at β = 3.5"),
    ([0.5] * 10, (), "holds at β = 3.5"), ([0.3] * 10, (0, 1, 2), "not read"),
    ([0.3] * 10, (0, 1), "β = 1 only")])
def test_sentence_rule(shares, thin, label):
    assert x.sentence(_cells(shares, thin))["label"] == label
