"""trackC_writeup/x13w.py (`design-X13w.md`): the shares, the writers' rule and the labels. No weights."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trackC_writeup import x13w as w  # noqa: E402

pytestmark = pytest.mark.pure


def test_shares_sum_to_one_and_split_the_mean():
    rng = np.random.default_rng(0)
    means = {k: rng.standard_normal(16) for k in w.components(4)}
    means["m1"] = means["m1"] + 100.0
    c = w.shares(means, 4)
    assert sum(c.values()) == pytest.approx(1.0) and set(c) == {"e", "a0", "m0", "a1", "m1", "a2", "m2", "a3", "m3"}
    assert w.writers(c) == ["m1"]


def test_writers_takes_the_fewest_in_order_of_share():
    assert w.writers({"a": 0.5, "b": 0.35, "c": 0.3, "d": -0.15}) == ["a", "b"]
    assert w.writers({"a": 0.9, "b": 0.1}) == ["a"]
    with pytest.raises(w.X13wError):
        w.writers({"a": 0.3, "b": 0.2})


def test_label_words():
    assert w.label((3,), (), (), ()) == "the break needs it"
    assert w.label((3,), (3, 4), (), ()) == "the break stays"
    assert w.label((3, 4), (4,), (), ()) == "partly"
    assert w.label((3,), (), (), (4,)).startswith("uninterpretable")
    assert w.label((), (), (), ()) == "no break to read"
