"""C1 unit 2's reading rule and its two token helpers (`trackC_writeup/c1_count.py`)."""
import numpy as np
import pytest

from trackC_writeup import c1_count as c1

pytestmark = pytest.mark.pure


def test_repeated_types_and_singletons():
    ids = np.array([5, 7, 5, 9, 9, 9, 2])
    assert c1.repeated_types(ids) == 2                       # 5 and 9
    assert c1.singletons(ids).tolist() == [1, 6]             # 7 and 2, by position


@pytest.mark.parametrize("m, rho, word", [(1.0, 0.9, "a repeat count"), (0.7, 0.8, "a repeat count"),
                                          (0.4, 0.99, "not a repeat count"), (2.5, 0.99, "not a repeat count"),
                                          (1.0, 0.3, "not a repeat count"), (1.6, 0.9, "partly"),
                                          (1.0, 0.6, "partly")])
def test_every_verdict_is_reachable(m, rho, word):
    assert c1.verdict(m, rho) == word


def test_reading_uses_the_median_ratio_and_refuses_no_repeats():
    r = np.array([10, 20, 30, 40, 50])
    out = c1.reading(r + 1, r)
    assert out["verdict"] == "a repeat count" and out["rho"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        c1.reading([1, 2], [0, 3])
    with pytest.raises(ValueError):
        c1.spearman([3, 3, 3], [1, 2, 3])                    # a constant count is not a correlation
