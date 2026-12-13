"""C5 M1y (`design-C5m1y.md`): the first-member matrix is causal, the member index, the centring on a given mean, the label."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1y as y


def test_first_member_matrix_is_causal_and_ties_members_to_the_first():
    ids = [9, 5, 7, 5, 7, 5, 3]          # id 5 at 1, 3, 5; id 7 at 2, 4
    P = y.first_member_matrix(ids)
    assert np.allclose(P.sum(1), 1.0)
    assert P[1, 1] == 1 and P[3, 1] == 1 and P[5, 1] == 1 and P[4, 2] == 1 and P[2, 2] == 1
    assert np.all(np.triu(P, 1) == 0)      # a row reads only itself and earlier positions: no later position leaks in
    x = np.arange(7, dtype=np.float32)[:, None]
    z = P @ x
    assert z[1, 0] == z[3, 0] == z[5, 0] == 1.0 and z[2, 0] == z[4, 0] == 2.0 and z[0, 0] == 0 and z[6, 0] == 6


def test_the_group_mean_matrix_of_m1w_is_acausal_by_the_same_test():
    from trackC_writeup import c5_m1w as w
    P = w.group_matrix([9, 5, 7, 5, 7, 5, 3])
    assert np.any(np.triu(P, 1) != 0)


def test_member_index_and_position_zero():
    mem, first = y.member_index([5, 5, 5, 2, 5])       # position 0 is not a member: the group is {1, 2, 4}
    assert mem.tolist() == [2, 4] and first.tolist() == [1, 1]


def test_centred_with_mean_uses_the_given_mean():
    U = np.eye(3)[:, :2].astype(np.float32) + 0.0
    U = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
    mu = np.array([[0.5, 0.5]])
    C = y.centred_with_mean(U, mu)
    assert np.allclose(np.linalg.norm(C, axis=1), 1.0) and np.allclose(C[0], -C[1])


def test_label_and_sentence():
    assert y.label(0.6) == "necessary" and y.label(0.05) == "not necessary" and y.label(0.3) == "partly"
    assert y.sentence(["partly", "partly", "necessary"]) == "partly" and y.sentence(["partly", "necessary", "not necessary"]) == "mixed"
