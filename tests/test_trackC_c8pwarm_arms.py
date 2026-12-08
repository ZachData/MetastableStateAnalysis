"""C8′ (warm″): arm − start cells."""
import numpy as np
import pytest

from trackC_writeup import c8pwarm_arms as wa

pytestmark = pytest.mark.deps


def test_minus_start_signs_and_refusal():
    start = np.array([1.0] * 40)
    C = {"t": np.column_stack([np.full(40, 3), np.full(40, 1)])}
    cells = wa.minus_start(C, start, ["t"])["t"]
    assert cells[0]["mean"] == 2.0 and cells[0]["p"] < 0.05
    assert cells[1]["mean"] == 0.0
    with pytest.raises(wa.C8pwarmArmsRefused):
        wa.minus_start(C, start[:10], ["t"])
