"""B7′ (c): classes, the stratified contrast, the plants (`trackB_circuit/design-B7pc.md`)."""
import numpy as np
import pytest

pytestmark = pytest.mark.deps  # imports trackB_circuit (torch-side modules)

from trackB_circuit import b7pc_types as m

C = {n: j for j, n in enumerate(m.CLASSES)}


def test_classes_in_order():
    # tokens:  0 "The" 1 " cat" 2 " sat" 3 "." 4 " The" 5 " cat" 6 "s" 7 " sat"
    ids = np.array([10, 11, 12, 13, 14, 11, 15, 12])
    strs = ["The", " cat", " sat", ".", " The", " cat", "s", " sat"]
    i = np.array([7, 7, 7, 7, 6, 6, 5, 7, 7])
    k = np.array([7, 6, 2, 3, 5, 1, 2, 0, 4])
    got = [m.CLASSES[c] for c in m.classify(ids, strs, i, k)]
    # 7→7 self; 7→6 prev; 7→2 dup (" sat"); 7→3: t[2] = " sat" = t[7], so ind before delim;
    # 6→5 prev; 6→1: " cat" ≠ "s", t[0] ≠ "s", breaks at 2..6, other... 6→1 not word (breaks);
    # 5→2: t[1] = " cat" = t[5] → ind; 7→0: other; 7→4: other
    assert got == ["self", "prev", "dup", "ind", "prev", "other", "ind", "other", "other"]


def test_word_and_delim():
    ids = np.array([1, 2, 3, 4, 5])
    strs = [" un", "believ", "able", " (", "x"]
    assert m.CLASSES[m.classify(ids, strs, np.array([2]), np.array([0]))[0]] == "word"
    assert m.CLASSES[m.classify(ids, strs, np.array([4]), np.array([2]))[0]] == "other"   # " (" breaks
    assert m.CLASSES[m.classify(ids, strs, np.array([4]), np.array([1]))[0]] == "other"
    ids2 = np.array([1, 2, 3, 4])
    strs2 = ["a", "\n", "b", "c"]
    assert m.CLASSES[m.classify(ids2, strs2, np.array([3]), np.array([1]))[0]] == "delim"


def test_lowest_keeps_n1_per_stratum():
    rng = np.random.default_rng(0)
    inv = rng.integers(0, 5, 200)
    n1 = np.bincount(inv, minlength=5) // 3
    kept = m._lowest(inv, rng.random(200), n1)
    assert (np.bincount(inv, weights=kept, minlength=5) == n1).all()


def _st(inv, q_of):
    return {"inv": inv, "n": len(q_of), "q_of": np.asarray(q_of), "mask": np.ones(inv.size, bool)}


def test_mh_is_zero_where_pooled_is_not():
    # two strata (prompts 0 and 1), type-blind inside each, as math check 2
    # stratum 0: 0.9 kept, 0.8 class 0 among both kept and switched; stratum 1: 0.1, 0.2
    inv = np.repeat([0, 1], 1000)
    c0 = np.r_[np.zeros(720), np.full(180, 6), np.zeros(80), np.full(20, 6)]
    k0 = np.r_[np.ones(900), np.zeros(100)]
    c1 = np.r_[np.zeros(20), np.full(80, 6), np.zeros(180), np.full(720, 6)]
    k1 = np.r_[np.ones(100), np.zeros(900)]
    cls = np.r_[c0, c1].astype(int)
    kept = np.r_[k0, k1].astype(bool)
    sm = m.sums(cls, kept, _st(inv, [0, 1]), Q=2)
    D = sm["num"].sum(0) / sm["den"].sum()
    assert abs(D[0]) < 1e-12 and abs(D.sum()) < 1e-12
    pooled = cls[kept].tolist().count(0) / kept.sum() - cls[~kept].tolist().count(0) / (~kept).sum()
    assert abs(pooled - 0.48) < 1e-12


def test_effect_plant_raises_class():
    rng = np.random.default_rng(1)
    inv = np.repeat(np.arange(20), 100)
    cls = rng.integers(0, 7, inv.size)
    n1 = np.full(20, 50)
    st = _st(inv, np.arange(20) % 7)
    kept = m.plant_effect(st, n1, cls, 3, 2.0, rng)
    assert (np.bincount(inv, weights=kept, minlength=20) == n1).all()
    sm = m.sums(cls, kept, st)
    assert sm["num"].sum(0)[3] / sm["den"].sum() > 0.2


def test_jackknife_of_a_mean_is_the_standard_error():
    x = np.array([0.3, 0.1, 0.4, 0.15, 0.9, 0.2, 0.6])
    M = m.jk_matrix(7)
    theta = (M @ x) / M.sum(1)
    lo, hi = m._iv_jk(theta)
    se = x.std(ddof=1) / np.sqrt(7)
    assert abs((hi - lo) / 2 - m.T_6 * se) < 1e-12
    assert m._iv_jk(np.r_[theta[:3], np.nan, theta[4:]]) is None
