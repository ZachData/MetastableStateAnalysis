"""X20e (thread X21): the pure parts of `trackC_writeup/x21e.py`."""
import numpy as np
import pytest

from trackC_writeup import x21e as xe

pytestmark = pytest.mark.pure


def _setup(seed=0, n=12, d=10, self_w=None):
    rng = np.random.default_rng(seed)
    X = xe.ln_hat(rng.standard_normal((n, d)), 1e-5)
    L = rng.standard_normal((n, n))
    P = np.exp(np.tril(L) - np.triu(np.full((n, n), np.inf), 1))
    P /= P.sum(1, keepdims=True)
    if self_w is not None:
        P = (1 - self_w) * P + self_w * np.eye(n)
    M = rng.standard_normal((d, d))
    return X, P, M


def test_ln_hat_rows_centred_unit_variance():
    X = xe.ln_hat(np.random.default_rng(1).standard_normal((5, 8)) * 3 + 2, 0.0)
    assert np.allclose(X.mean(1), 0) and np.allclose((X ** 2).mean(1), 1)


def test_known_answers_hold_and_split_sums():
    X, P, M = _setup()
    ids = np.array([1, 2, 3, 2, 5, 1, 7, 2, 9, 3, 1, 4])
    from trackC_writeup.c5_m1u import same_pairs
    si, sk, _ = same_pairs(ids)
    st = xe.head_stats(X, P, M, si, sk)
    assert st["K1"] < 1e-12 and st["K2"] < 1e-12
    assert st["n_same"] == len(si) > 0


def test_no_mixing_gives_no_A_part():
    X, _, M = _setup(2)
    st = xe.head_stats(X, np.eye(X.shape[0]), M, np.array([], int), np.array([], int))
    assert st["r"] < 1e-12                     # y = x: A changes no inner product (the math check's item 2)


def test_A_part_grows_with_mixing():
    X, P, M = _setup(3, n=40, d=16)
    hi = xe.head_stats(X, 0.1 * P + 0.9 * np.eye(40), M, np.array([], int), np.array([], int))["r"]
    lo = xe.head_stats(X, P, M, np.array([], int), np.array([], int))["r"]
    assert hi < lo


def test_symmetric_M_has_no_A_part():
    X, P, M = _setup(4)
    st = xe.head_stats(X, P, M + M.T, np.array([], int), np.array([], int))
    assert st["r"] < 1e-12


def test_label_bands():
    assert xe.label(0.1) == "A's part is small"
    assert xe.label(0.3) == "intermediate"
    assert xe.label(0.6) == "comparable"


def test_bootstrap_interval_brackets_median():
    vals = {f"p{i}": [float(i) - 3, float(i) - 2.5] for i in range(7)}
    lo, hi = xe.boot_median_by_prompt(vals, 0, n=500)
    med = np.median([v for vs in vals.values() for v in vs])
    assert lo <= med <= hi


def test_distance_rate_matches_brute_force_and_ignores_centring():
    from trackC_writeup import x21e_beside as b
    rng = np.random.default_rng(5)
    X, Y, M = xe.ln_hat(rng.standard_normal((10, 8)), 1e-5), rng.standard_normal((10, 8)), rng.standard_normal((8, 8))
    i, k = np.array([1, 2, 3]), np.array([5, 7, 9])
    brute = [2 * (X[a] - X[c]) @ (M @ Y[a] - M @ Y[c]) for a, c in zip(i, k)]
    assert np.allclose(b.dist_rates(X, Y, M, i, k), brute)
    assert np.allclose(b.dist_rates(X - X.mean(0), Y - Y.mean(0), M, i, k), brute)
    S, A = xe.sym_anti(M)
    assert np.allclose(b.dist_rates(X, Y, S, i, k) + b.dist_rates(X, Y, A, i, k), brute)
