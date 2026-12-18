"""S4′ U3c: the source split and typing of `trackS_subspace/s4p_u3c.py` (pure)."""
import numpy as np
import pytest

from trackS_subspace import s4p_u3c as c

pytestmark = pytest.mark.pure


def _ln(x, w, b, eps=1e-5):
    xc = x - x.mean(-1, keepdims=True)
    return xc / np.sqrt((xc ** 2).mean(-1, keepdims=True) + eps) * w + b


def test_stream_split_is_exact_and_c_splits_up_to_a_row_constant():
    rng = np.random.default_rng(0)
    n, d, e = 12, 16, 4
    E, A = rng.normal(size=(n, d)), rng.normal(size=(n, d))
    w, b = rng.normal(size=d), rng.normal(size=d)
    h, hE, hW = c.stream_split(E + A, E, w, b)
    assert np.allclose(h, _ln(E + A, w, b), atol=1e-12)
    assert np.allclose(h, hE + hW + b, atol=1e-12)
    M, u = rng.normal(size=(d, e)) @ rng.normal(size=(e, d)), rng.normal(size=d)
    C, CE, CW = c.content_parts(h, hE, hW, M, u)
    assert c.row_spread(C - CE - CW) < 1e-10
    assert c.row_spread(CE) > 1e-3                       # the parts themselves vary along rows


def test_pure_embedding_stream_has_no_written_part():
    rng = np.random.default_rng(1)
    E = rng.normal(size=(8, 10))
    _, hE, hW = c.stream_split(E, E, np.ones(10), np.zeros(10))
    assert np.abs(hW).max() == 0


def test_read_src_labels_written_and_embedding():
    wr = np.array([[0, 30, 1, 0]] * 6)                   # (emb_only, wr_only, both, neither) per item
    em = np.array([[30, 0, 1, 0]] * 6)
    assert c.read_src(wr)["reading"] == "written" and c.read_src(wr)["f_W"] == 1.0
    assert c.read_src(em)["reading"] == "embedding" and c.read_src(em)["f_W"] == 0.0
    assert c.read_src(em)["cells"]["emb_only"] == 180


def test_disagreement_rule_refuses_when_parts_agree():
    src = np.zeros((4, 3, 3, 4), dtype=np.int64)
    src[..., 2] = 50                                     # both pick k everywhere
    src[0, 0, 0, 0] = 5
    t = {"src": src}
    r = c.step_read_src(t)
    assert r["disagreement"] < c.DISAGREE_MIN
    assert all(x["reading"] == "not separable by source" for x in r["classes"].values())


def test_plant_check_kinds():
    assert c.plant_src_check("E", (60, 0, 40, 0))["passed"]
    assert not c.plant_src_check("W", (60, 0, 40, 0))["passed"]
    assert not c.plant_src_check("E", (10, 0, 10, 0))["evaluable"]
