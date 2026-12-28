"""trackC_writeup/x19t_bulk.py: one large eigenvalue must not carry the reading unseen (no model)."""
import json

import numpy as np
import pytest

from trackC_writeup import x19t_bulk as B

pytestmark = pytest.mark.pure


def test_one_large_positive_eigenvalue_hides_a_repulsive_rest():
    r = B.head_stats(np.diag([10.0, -1.0, -1.0, -1.0]))
    assert r["e2"] == pytest.approx(100 / 103) and r["e2_rest"] == 0.0
    assert r["top_share"] == pytest.approx(100 / 103) and r["top_positive"] == 1.0


def test_movement_is_not_norm_growth():
    a = np.eye(3)[None, None]
    assert B.movement(a, -a) == [pytest.approx(2.0)]              # same norm, moved twice its size


def test_toy_writes_its_record(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "SCORED", ("H8",))
    monkeypatch.setattr(B, "SEEDS", (1,))
    d = tmp_path / "arms" / "H8_s1"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    np.savez(d / "cores.npz", s0=rng.standard_normal((2, 2, 4, 4)), **{f"s{B.STEPS}": rng.standard_normal((2, 2, 4, 4))})
    B.toy(tmp_path)
    got = json.loads((tmp_path / "arms" / "bulk.json").read_text())
    assert len(got["arms"]["H8"]["s1"]["e2_rest"]) == 2
