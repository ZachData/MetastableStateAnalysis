"""C8′ (m)'s data-order hook (`trackC_writeup/c8pm_train.py`, D5 (b)): synthetic rows only."""
import numpy as np
import pytest

from trackC_writeup import c8pm_train as t

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

W, B = (4, 12), 16                       # a window of 8 iterations of 16 rows


def _rows():
    return np.arange(20 * B * 3, dtype=np.uint16).reshape(20 * B, 3)   # row r holds 3r .. 3r + 2


def _ref(rows, i):
    return np.asarray(rows[i * B:(i + 1) * B])


def test_identity_order_is_batch_of_and_the_permutation_is_a_bijection():
    rows = _rows()
    perm = t.order(1, W, B)
    rep = t.check_hook(rows, perm, W, B, ref_batch=_ref)
    assert rep["bijection"] and rep["identity_is_batch_of"]
    assert rep["overlap_expected"] == pytest.approx(B / (W[1] - W[0]))
    seen = np.concatenate([t.batch_rows(perm, i, W, B) for i in range(*W)])
    assert sorted(seen) == list(range(W[0] * B, W[1] * B))            # every window row once
    assert not np.array_equal(t.batch_of(rows, perm, W[0], W, B), _ref(rows, W[0]))


def test_check_refuses_a_bad_order_or_a_wrong_index():
    rows = _rows()
    perm = t.order(1, W, B)
    bad = perm.copy()
    bad[0] = bad[1]                                                    # a row twice, one dropped
    with pytest.raises(t.C8pmTrainRefused, match="permutation"):
        t.check_hook(rows, bad, W, B, ref_batch=_ref)
    with pytest.raises(t.C8pmTrainRefused, match="identity"):
        t.check_hook(rows, perm, W, B, ref_batch=lambda r, i: _ref(r, i + 1))   # off by one
    with pytest.raises(t.C8pmTrainRefused, match="equals"):
        t.check_hook(rows, t.order(None, W, B), W, B, ref_batch=_ref)        # the identity is not a new order
    with pytest.raises(t.C8pmTrainRefused, match="outside"):
        t.batch_rows(perm, W[1], W, B)


def test_real_constants():
    assert t.WINDOW == (256, 384) and t.UNTIL_R == 352
    assert t.SAVES == (272, 280, 288, 304, 320, 336, 352)
    assert len(t.order()) == 128 * 1024
