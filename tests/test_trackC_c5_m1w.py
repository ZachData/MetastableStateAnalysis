"""C5 M1w (`design-C5m1w.md`): the group-mean matrix, the recovery label and the sentence rule."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1w as w


def test_group_matrix_averages_members_only_and_is_row_stochastic():
    ids = [9, 5, 7, 5, 7, 5, 3]         # id 5 at 1,3,5; id 7 at 2,4; position 0 and id 3 untouched
    P = w.group_matrix(ids)
    assert np.allclose(P.sum(1), 1.0) and P[0, 0] == 1 and P[6, 6] == 1
    assert np.allclose(P[1, [1, 3, 5]], 1 / 3) and np.allclose(P[2, [2, 4]], 0.5) and P[1, 2] == 0
    x = np.arange(7, dtype=np.float32)[:, None]
    y = P @ x
    assert y[1, 0] == y[3, 0] == y[5, 0] == 3.0 and y[2, 0] == y[4, 0] == 3.0 and y[0, 0] == 0 and y[6, 0] == 6
    assert np.array_equal(w.group_matrix(ids, identity=True), np.eye(7, dtype=np.float32))


def test_position_zero_with_a_repeated_id_is_not_a_member():
    P = w.group_matrix([5, 5, 5, 2])    # id 5 at 0, 1, 2: the group is {1, 2}
    assert P[0, 0] == 1 and np.allclose(P[1, [1, 2]], 0.5) and P[1, 0] == 0


def test_label_and_sentence():
    assert w.label(0.6) == "necessary" and w.label(0.05) == "not necessary" and w.label(0.3) == "partly"
    assert w.sentence(["partly", "partly", "necessary"]) == "partly" and w.sentence(["partly", "necessary", "not necessary"]) == "mixed"
