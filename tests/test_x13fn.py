"""trackC_writeup/x13fn.py: the planted checks of design-X13fn.md on a token matrix with the real rows' shape of
repetition (a skewed vocabulary), and the group sums against a direct loop."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trackC_writeup import x13fn as x  # noqa: E402


@pytest.fixture(scope="module")
def toks():
    rng = np.random.default_rng(0)
    ids = np.minimum(rng.zipf(1.3, (16, 1024)), 3000)          # skewed, like text: a few tokens, a long tail
    return ids, x.Folds(ids)


def _per_position(ids, fn):
    return fn(ids[:, :-1].reshape(-1), ids[:, 1:].reshape(-1))


def test_planted_unigram_bigram_and_null(toks):
    ids, folds = toks
    rng = np.random.default_rng(1)
    emb, pair = rng.standard_normal(3001), rng.standard_normal((3001, 3001))
    n = folds.n
    y = np.stack([_per_position(ids, lambda p, c: emb[c]) + 0.05 * rng.standard_normal(n),
                  _per_position(ids, lambda p, c: pair[p, c]) + 0.05 * rng.standard_normal(n),
                  rng.standard_normal(n)], 1)
    uni, bi = folds.r2(y)
    assert uni[0] > 0.7 and abs(bi[0] - uni[0]) < 0.1          # a function of the current token
    assert bi[1] - uni[1] > 0.3                                # a function of the pair
    assert -0.2 < uni[2] < 0.01 and -0.2 < bi[2] - uni[2] < 0.01     # noise: the folds do not leak


def test_group_sums_match_a_loop_and_constant_units_are_dropped(toks):
    ids, folds = toks
    g = folds.uni[:500]
    y = np.random.default_rng(2).standard_normal((500, 3))
    s, n = x._group_sums(g, y, int(folds.uni.max()) + 1)
    for t in np.unique(g)[:20]:
        assert np.allclose(s[t], y[g == t].sum(0)) and n[t] == (g == t).sum()
    z = np.stack([np.ones(folds.n), np.random.default_rng(3).standard_normal(folds.n)], 1)
    assert x.summary(folds, z)["n"] == 1


def test_wrong_length_is_refused(toks):
    _, folds = toks
    with pytest.raises(x.X13fnError):
        folds.r2(np.zeros((folds.n - 1, 2)))


def test_half_precision_does_not_move_the_median(toks):
    ids, folds = toks
    rng = np.random.default_rng(4)
    emb = rng.standard_normal((3001, 8))
    y = (emb[ids[:, 1:].reshape(-1)] + rng.standard_normal((folds.n, 8))).astype(np.float32)
    a, b = x.summary(folds, y), x.summary(folds, y.astype(np.float16))
    assert abs(a["uni"] - b["uni"]) < 1e-3 and abs(a["gain"] - b["gain"]) < 1e-3


def test_beside_variances_separate_token_and_context_parts():
    from trackC_writeup import x13fn_beside as b
    rng = np.random.default_rng(5)
    tok = rng.integers(0, 4, 4000)
    emb = rng.standard_normal((4, 6)) * 3
    ctx = 0.5 * rng.standard_normal((4000, 6))
    v = b.variances(emb[tok] + ctx + 10.0, tok)                # a large shared vector moves only the norm
    assert v["within"] == pytest.approx(6 * 0.25, rel=0.05)
    assert v["total"] > v["within"] * 5 and v["norm2"] > 500
