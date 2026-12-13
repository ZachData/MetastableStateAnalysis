"""C5 M1r (`design-C5m1r.md`): the same-id mask, the masked moments, the label rule."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1r as r
from trackC_writeup.c5_m1x import moments


def test_mask_zeroes_off_diagonal_equal_ids_only_and_counts_them():
    ids = [5, 6, 5, 7, 5, 6]
    m = r.same_id_mask(ids)
    assert m.shape == (6, 6) and np.all(np.diag(m) == 1.0)
    assert m[0, 2] == m[2, 0] == m[0, 4] == m[1, 5] == 0.0 and m[0, 1] == 1.0
    assert int((m == 0).sum()) == r.n_masked(ids) == 3 * 2 + 2 * 1


def test_masked_moments_with_empty_mask_equal_the_plain_ones_and_drop_the_masked_pairs():
    rng = np.random.default_rng(0)
    U = rng.normal(size=(12, 6))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    G = U @ U.T
    assert np.allclose(r.moments_masked(G, np.ones((12, 12))), moments(G), rtol=1e-12)
    ids = [0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9]
    mk = r.same_id_mask(ids)
    G2 = G.copy()
    G2[mk == 0] = 0.0
    assert np.allclose(r.moments_masked(G, mk), moments(G2), rtol=1e-12)       # a zeroed pair adds 0 to every power


def test_label_rule():
    assert r.masked_label(0.05, 0.15) == "same-id pairs are all of it"
    assert r.masked_label(0.16, 0.15) == "a residual in other pairs"
    assert r.masked_label(0.50, 0.15) == "a residual in other pairs"
    assert r.masked_label(0.60, 0.15) == "a residual in other pairs"          # above dedup counts as a residual
    assert r.masked_label(0.12, 0.30) == "between"
    assert r.masked_label(None, 0.15) == "not read"


def test_planted_checks_pass():
    assert all(r.planted_checks()["checks"].values())
