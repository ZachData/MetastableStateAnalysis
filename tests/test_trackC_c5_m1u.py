"""C5 M1u (`design-C5m1u.md`): the pair set, the readers and the sentence rule on planted input."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1u as u


def test_same_pairs_excludes_position_zero_and_counts():
    ids = [5, 7, 5, 9, 5, 7]            # id 5 at 0,2,4; id 7 at 1,5
    i, j, c = u.same_pairs(ids)
    assert sorted(zip(i.tolist(), j.tolist())) == [(1, 5), (2, 4)]    # (0,2), (0,4) dropped: position 0
    assert c.tolist() == [2, 3] or sorted(c.tolist()) == [2, 3]


def test_rho_label_and_sentence():
    assert u.rho_label(-0.5).startswith("farther") and u.rho_label(0.5) == "part less" and u.rho_label(0.0) == "no clear dependence"
    assert u.rho_label(float("nan")) == "not read"
    assert u.sentence(["not read"] * 3) == "not read" and u.sentence(["part less", "part less", "no clear dependence"]) == "part less"
    assert u.sentence(["part less", "no clear dependence", "not read"]) == "mixed"


def test_cell_reads_a_planted_parting():
    rng = np.random.default_rng(0)
    pairs = 40
    gap = rng.integers(1, 100, pairs)
    cnt = rng.integers(2, 6, pairs)
    G = np.stack([1.0 - (t / 24.0) * np.clip(gap / 100.0, 0.05, 1.0) * 1.2 for t in range(u.T)])      # farther pairs part more
    M = {}
    for p in u.V1:
        M[(0, 512, p)] = {"G_raw": G.tolist(), "G_cen": G.tolist(), "i": [1] * pairs, "j": (1 + gap).tolist(), "count": cnt.tolist()}
    c = u.cell(M, 0, 512, "raw")
    assert c["U2"]["rho"] < -0.9 and c["U2"]["label"].startswith("farther")
    assert c["parting_state"] is not None and c["U2"]["terciles_final_median"][0] > c["U2"]["terciles_final_median"][2]


def test_partial_spearman_removes_a_shared_cause():
    from trackC_writeup import c5_m1u_beside as b
    rng = np.random.default_rng(1)
    z = rng.normal(size=500)
    x = z + 0.3 * rng.normal(size=500)
    y = z + 0.3 * rng.normal(size=500)
    assert np.corrcoef(x, y)[0, 1] > 0.8 and abs(b.partial_spearman(x, y, z)) < 0.15
    w = rng.normal(size=500)
    assert b.partial_spearman(w + z, w - z, z) > 0.4          # unrelated to z once it is removed: w with w
