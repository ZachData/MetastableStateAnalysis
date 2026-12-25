"""X19g‴'s rule (`trackC_writeup/design-X19g3.md`)."""
import pytest

from trackC_writeup import x19g3 as m

pytestmark = pytest.mark.pure


def test_recovery():
    assert m.recovery(1.0, 0.4) == pytest.approx(1.0)
    assert m.recovery(0.4, 0.4) == 0.0
    assert m.recovery(0.7, 0.4) == pytest.approx(0.5)


def test_step_label():
    assert m.step_label(0.05, [0.0, 0.01]) == "not L7H8's"
    assert m.step_label(0.2, [0.1, 0.19]) == "L7H8 parts them"
    assert m.step_label(0.2, [0.1, 0.2]) == "one of several"


def test_sentence_and_reading():
    assert m.sentence("one of several", "one of several") == "one of several"
    assert m.sentence("one of several", "not L7H8's") == "frames differ"
    assert m.reading(["not L7H8's", "one of several", "one of several"]) == "one of several"
    assert m.reading(["frames differ", "frames differ", "not L7H8's"]) == "mixed"
