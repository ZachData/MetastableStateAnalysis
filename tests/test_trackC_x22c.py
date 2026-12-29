"""X22 stage B's leftovers: the direction numbers on constructed cases, and the control's word."""
import numpy as np
import pytest

from trackC_writeup import x22c

pytestmark = pytest.mark.pure


def test_known_answers_pass():
    x22c.known(d=256)


def test_one_direction_that_is_not_the_bias_one():
    rng = np.random.default_rng(1)
    e, u = (rng.standard_normal(256) for _ in range(2))
    e, u = e / np.linalg.norm(e), u / np.linalg.norm(u)
    assert x22c.word(x22c.numbers(np.tile(e, (48, 1)), u)) == "one direction"


def test_the_word_reads_the_control_first():
    assert x22c.word_x4(5, 1, 3) == "no reading: the control returns them"
    assert x22c.word_x4(5, 3, 0) == "hidden by the shared vector"
    assert x22c.word_x4(5, 1, 0) == "not hidden"
    assert x22c.word_x4(5, 2, 0) == "partly"


def test_the_top_direction_control_leaves_the_given_direction_alone():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((20, 16)).astype(np.float32)
    u = np.zeros(16)
    u[0] = 1.0
    X[:, 1] *= 20
    out, share = x22c.remove_top({"p": [X]}, u)
    assert np.allclose(out["p"][0][:, 0], X[:, 0], atol=1e-4)
    assert np.abs(out["p"][0][:, 1]).mean() < np.abs(X[:, 1]).mean() / 5 and share > 0.5
