"""X19e's P-OV4 producer on planted attention: the score is C4's, the sequences are C4's. No model is loaded."""
import numpy as np
import pytest

from trackC_writeup import c4_read
from trackC_writeup import x19e_ind as xi

pytestmark = pytest.mark.pure


def test_sequences_are_c4s_repeated_once():
    s = xi.sequences()
    L = c4_read.IND_LEN
    assert s.shape == (c4_read.IND_N, 2 * L)
    assert (s[:, :L] == s[:, L:]).all() and s.min() >= 1000 and s.max() < 50000


def test_a_planted_induction_head_scores_one_and_uniform_scores_low():
    L, n = c4_read.IND_LEN, 2 * c4_read.IND_LEN
    A = np.tril(np.ones((2, 12, 12, n, n)))
    A /= A.sum(-1, keepdims=True)                            # uniform causal attention
    for i in range(L, n):
        A[:, 5, 1, i] = 0.0
        A[:, 5, 1, i, i - L + 1] = 1.0                       # layer 5 head 1 attends to the token after its copy
    sc = xi.scores(A)
    assert sc.shape == (12, 12) and sc[5, 1] == pytest.approx(1.0)
    assert np.delete(sc.ravel(), 5 * 12 + 1).max() < 0.02
