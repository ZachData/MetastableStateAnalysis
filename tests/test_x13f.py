"""trackC_writeup/x13f.py: the score on a planted head, the dating rule and the words (design-X13f.md gate 3)."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trackC_writeup import x13f as x  # noqa: E402


def _att(n=2, layers=3, heads=4, half=8):
    T = 2 * half
    a = np.tril(np.ones((T, T)))
    a = a / a.sum(1, keepdims=True)                       # uniform causal attention
    return np.broadcast_to(a, (n, layers, heads, T, T)).copy()


def test_a_planted_previous_token_head_and_induction_head_are_found():
    half = 8
    att = _att(half=half)
    att[:, 1, 2] = 0.0
    att[:, 2, 3] = 0.0
    for i in range(2 * half):
        att[:, 1, 2, i, max(i - 1, 0)] = 1.0
        att[:, 2, 3, i, i - half + 1 if i >= half else 0] = 1.0
    s = x.scores(att, half)
    assert s["prev"][1, 2] == pytest.approx(1.0) and x.head_name(s["prev"]) == "L1H2"
    assert s["ind"][2, 3] == pytest.approx(1.0) and x.head_name(s["ind"]) == "L2H3"
    assert s["prev"][0, 0] < 0.5                            # uniform attention: the mean of 1/(i+1)
    assert "ind" not in x.scores(att[:, :, :, :half, :half], half)


def test_formed_needs_the_value_to_stay():
    ser = {0: 0.1, 4: 0.6, 8: 0.2, 16: 0.55, 32: 0.9}
    assert x.formed(ser, 0.5) == 16
    assert x.formed(ser, 0.7) == 32
    assert x.formed(ser, 0.95) is None
    assert x.formed({0: 0.9, 4: 0.1}, 0.5) is None


def test_words_against_a_window():
    assert x.word(32, 32, 48, 4000) == "before"            # the window is (32, 48]
    assert x.word(40, 32, 48, 4000) == "inside"
    assert x.word(48, 32, 48, 4000) == "inside"
    assert x.word(64, 32, 48, 4000) == "after"
    assert x.word(None, 32, 48, 4000) == "not formed by 4000"


def test_known_answer_compares_every_head():
    a = np.random.default_rng(0).uniform(size=(6, 8))
    recs = {k: {"states": {"4000": {"prev": a.tolist()}}} for k in ("F", "A0")}
    g3 = {"arms": {k: {"prev_token": a.tolist()} for k in ("F", "A0")}}
    assert x.known_answer(recs, g3)["pass"]
    g3["arms"]["A0"]["prev_token"] = (a + 0.01).tolist()
    assert not x.known_answer(recs, g3)["pass"]
