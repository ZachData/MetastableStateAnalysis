"""X19h′'s pure pieces (`trackC_writeup/design-X19hp.md`)."""
import numpy as np
import pytest

from trackC_writeup import x19hp as m

pytestmark = pytest.mark.pure


def test_top_k_takes_highest_and_breaks_ties_by_index():
    s = np.zeros((3, 4))
    s[2, 1], s[0, 3], s[1, 0] = 5.0, 4.0, 4.0
    assert m.top_k(s, 3) == [(0, 3), (1, 0), (2, 1)]
    assert m.top_k(s, 2) == [(0, 3), (2, 1)]          # (0, 3) before (1, 0) on the tie


def test_rnd_draws_layer_matched_outside_the_set_and_fixed():
    mem = [(3, 1), (3, 2), (10, 0)]
    d = m.rnd_draws(mem, "paper", n=5, n_heads=4)
    for row in d:
        assert sorted(l for l, _ in row) == [3, 3, 10]
        assert not set(row) & set(mem)
        assert len(set(row)) == 3
    assert d == m.rnd_draws(mem, "paper", n=5, n_heads=4)
    assert d != m.rnd_draws(mem, "floor", n=5, n_heads=4)


def test_label_is_strictly_outside_every_null():
    n = [-0.2, 0.1, 0.3]
    assert m.label(0.31, n) == "raises"
    assert m.label(0.3, n) == "inside"
    assert m.label(-0.21, n) == "lowers"


def test_set_reading():
    assert m.set_reading(["raises", "raises", "inside"]) == "raises"
    assert m.set_reading(["raises", "raises", "lowers"]) == "mixed"
    assert m.set_reading(["lowers", "lowers", "lowers"]) == "lowers"
    assert m.set_reading(["inside", "inside", "raises"]) == "inside"
    assert m.set_reading(["inside", "raises", "lowers"]) == "mixed"


def test_by_length_groups_without_padding():
    assert m.by_length([5, 7, 5, 6, 7]) == [[0, 2], [1, 4], [3]]


def test_scaled_cores_scale_the_summed_edit():
    from trackC_writeup.x19hp_n2s import scaled_cores
    rng = np.random.default_rng(0)
    frames = [[{"K": rng.normal(size=(4, 4))} for _ in range(2)]]
    arms = {(0, h): {"Kp": frames[0][h]["K"] + rng.normal(size=(4, 4))} for h in range(2)}
    _, full = scaled_cores(frames, arms, {(0, 0), (0, 1)}, 1.0)
    cores, half = scaled_cores(frames, arms, {(0, 0), (0, 1)}, 0.5)
    assert abs(half - 0.5 * full) < 1e-12
    _, one = scaled_cores(frames, arms, {(0, 1)}, 1.0)
    assert np.array_equal(scaled_cores(frames, arms, {(0, 1)}, 1.0)[0][0][0], frames[0][0]["K"])
    assert one < full
