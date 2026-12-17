"""X19g's rule on constructed series (no model, no data)."""
import pytest

from trackC_writeup import x19g

pytestmark = pytest.mark.pure


def test_first_not_weakened():
    o = {1000: "weakened", 2000: "weakened", 4000: "weakened", 8000: "survives", 143000: "survives"}
    assert x19g.first_not_weakened(o) == 8000
    assert x19g.first_not_weakened({1000: "survives", 2000: "weakened", 143000: "weakened"}) is None


def test_first_recovered_and_reading():
    me2 = {1000: 0.0, 2000: 0.1, 8000: 0.3, 143000: 0.6}
    assert x19g.first_recovered(me2) == 8000
    assert x19g.first_recovered({1000: 0.4, 2000: 0.1}) is None       # 1000 itself does not count
    assert x19g.reading(4000, 8000) == "fades before the members recover"
    assert x19g.reading(8000, 8000) == "with"
    assert x19g.reading(16000, 8000) == "after"
    assert x19g.reading(8000, None) == "fades before the members recover"
    assert x19g.reading(None, 8000) == "not vanished by 143000"


def test_a_step_that_says_nothing_leaves_the_crossing_unresolved():
    # CodeRabbit on #485: a refused, unresolvable or unread step before the first "not weakened" one could hold it
    for unk in x19g.UNKNOWN:
        o = {1000: "weakened", 2000: "weakened", 4000: "weakened", 8000: unk, 16000: "survives"}
        assert x19g.first_not_weakened(o) == x19g.UNRESOLVED
        assert x19g.reading(x19g.first_not_weakened(o), 4000).startswith("unresolved")
    # one after the crossing changes nothing
    assert x19g.first_not_weakened({2000: "weakened", 8000: "survives", 16000: "refused"}) == 8000


def test_lost_is_continued_reduction_not_the_crossing():
    """CodeRabbit on #486: "lost" lowers copying more than "weakened"; it is not evidence that the share vanished."""
    assert x19g.first_not_weakened({2000: "weakened", 4000: "weakened", 8000: "lost", 16000: "survives"}) == 16000
    assert x19g.first_not_weakened({2000: "lost", 8000: "lost"}) is None
