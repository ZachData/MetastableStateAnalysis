"""C5 M1l (`design-C5m1l.md`): the exact pair decomposition, the class partition and priority, the label rule, the planted checks."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1l as l


def _unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_decomposition_is_exact_and_classes_partition_the_total():
    rng = np.random.default_rng(0)
    A, B = _unit(rng.normal(size=(40, 16))), _unit(rng.normal(size=(40, 16)))
    ids = rng.integers(0, 10, 40)
    s = l.pair_stats(A @ A.T, B @ B.T, ids)
    n = 40
    direct = float((l.h(B @ B.T) - l.h(A @ A.T)).sum() / n ** 2)
    assert s["total"] == pytest.approx(direct, rel=1e-12)
    assert s["first"] + s["same"] + s["tight"] + s["rest"] == pytest.approx(1.0, abs=1e-12)


def test_class_priority_first_token_over_same_id_over_tight():
    d = 8
    A = np.tile(np.eye(d)[0], (6, 1))
    B = A.copy()
    B[1:] = _unit(np.eye(d)[:5] + 0.0)                 # parts rows 1..5 (orthogonal)
    ids = [7, 7, 7, 2, 3, 4]                           # row 0 shares an id with rows 1, 2; rows 1, 2 share too
    s = l.pair_stats(A @ A.T, B @ B.T, ids)
    # pairs (0, j) go to "first" even where ids match; pair (1, 2) goes to "same"; nothing else is "same"
    off = ~np.eye(6, dtype=bool)
    c = (l.h(B @ B.T) - l.h(A @ A.T)) / 36
    first = c[0, :].sum() + c[:, 0].sum() - c[0, 0]
    assert s["first"] == pytest.approx(first / c.sum(), rel=1e-9)
    assert s["same"] == pytest.approx((c[1, 2] + c[2, 1]) / c.sum(), rel=1e-9)


def test_label_first_match_order_and_default():
    z = {"first": 0, "same": 0, "tight": 0, "top5": 0, "neff_over_n": 0.5}
    assert l.label({**z, "first": 0.3}, z, z) == "the first token"
    assert l.label({**z, "same": 0.3, "tight": 0.9}, z, z) == "repeated tokens"
    assert l.label(z, {**z, "top5": 0.8, "neff_over_n": 0.05}, {**z, "neff_over_n": 0.5}) == "a few tokens"
    assert l.label({**z, "tight": 0.3}, z, z) == "tight pairs"
    assert l.label(z, z, z) == "no concentration beyond the null"
    assert l.sentence(["repeated tokens", "repeated tokens", "mixed"]) == "repeated tokens"
    assert l.sentence(["a", "b", "c"]) == "mixed"


def test_planted_checks_pass():
    assert all(l.planted_checks()["checks"].values())
