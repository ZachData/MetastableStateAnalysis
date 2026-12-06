"""B7′ (c′): the per-pair chance, separability and the plants (`trackB_circuit/design-B7pcp.md`)."""
import numpy as np
import pytest

pytestmark = pytest.mark.deps  # imports trackB_circuit (torch-side modules)

from trackB_circuit import b7pcp_position as m


def _random(seed, n=300, S=12):
    rng = np.random.default_rng(seed)
    inv = rng.integers(0, S, n)
    i = rng.integers(16, 80, n)
    o = np.minimum(rng.integers(0, 4, n), i)
    o2 = rng.integers(0, 90, n) if seed == 5 else np.minimum(rng.integers(0, 6, n), i)
    return o, o2, i, inv, S


@pytest.mark.parametrize("seed", [0, 5])   # 5: o′ can exceed i, as in a plant (GP-R's catch)
def test_chance_matches_brute_force(seed):
    o, o2, i, inv, S = _random(seed)
    E, Ev = m.chance(o, o2, i, inv, S)
    for r in range(o.size):
        e, ev = m.chance_brute(o, o2, i, inv, r)
        assert (np.isnan(e) and np.isnan(E[r])) or abs(e - E[r]) < 1e-12
        assert (np.isnan(ev) and np.isnan(Ev[r])) or abs(ev - Ev[r]) < 1e-12


def test_separable():
    inv = np.array([0, 0, 1, 1, 2, 3, 3])
    o = np.array([1, 1, 0, 2, 5, 0, 0])
    assert m.separable(o, inv, 4).tolist() == [False, False, True, True, False, False, False]


def test_permute_within_keeps_each_multiset():
    o, o2, i, inv, S = _random(1)
    p = m.permute_within(o2, inv, np.random.default_rng(3))
    for s in range(S):
        assert sorted(p[inv == s].tolist()) == sorted(o2[inv == s].tolist())
    assert not np.array_equal(p, o2)


def test_null_excess_is_zero_on_average_and_effect_moves_it():
    # within-stratum permutation null: mean over seeds of Σ(kept − E) ≈ 0 (math check 1)
    o, o2, i, inv, S = _random(2, n=2000, S=40)
    sep = m.separable(o, inv, S)
    tot = []
    for sd in range(300):
        p = m.permute_within(o2, inv, np.random.default_rng(sd))
        E, _ = m.chance(o, p, i, inv, S)
        tot.append(((p == o) - E)[sep].sum())
    assert abs(np.mean(tot)) < 4 * np.std(tot) / np.sqrt(len(tot))
    cls = np.zeros(o.size, dtype=np.int64)
    p = m.plant_effect(o, m.permute_within(o2, inv, np.random.default_rng(9)), cls, sep, 0, 0.2,
                       np.random.default_rng(9))
    E, _ = m.chance(o, p, i, inv, S)
    assert ((p == o) - E)[sep].mean() > 0.1
