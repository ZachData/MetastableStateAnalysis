"""S4′ U3's D5 atlas (`trackS_subspace/s4p_u3_atlas.py`): the overlap and its null."""
import numpy as np
import pytest

from trackS_subspace import s4p_u3_atlas as at

pytestmark = pytest.mark.pure


def test_overlap_bounds():
    U = np.linalg.qr(np.random.default_rng(0).standard_normal((64, 8)))[0]
    assert at.overlap(U, U) == pytest.approx(1.0)
    W = np.linalg.qr(np.random.default_rng(1).standard_normal((64, 8)))[0]
    perp = W - U @ (U.T @ W)
    perp = np.linalg.qr(perp)[0]
    assert at.overlap(U, perp) == pytest.approx(0.0, abs=1e-12)


def test_overlap_null_mean_is_r_over_d():
    x = at.overlap_null(4, 32, 4000, 0)
    assert x.mean() == pytest.approx(4 / 32, rel=0.05)


def test_head_bases_conventions():
    rng = np.random.default_rng(2)
    d, e = 12, 4
    w = {f"blocks.0.attn.{k}": rng.standard_normal((1, d, e)) for k in ("W_Q", "W_K", "W_V")}
    w["blocks.0.attn.W_O"] = rng.standard_normal((1, e, d))
    w["blocks.0.ln1.w"] = np.ones(d)
    b = at.head_bases(w, 0, 0, r=2)
    OV = w["blocks.0.attn.W_V"][0] @ w["blocks.0.attn.W_O"][0]          # row convention x ↦ x OV
    U, _, Vt = np.linalg.svd(OV.T)                                       # column convention
    assert at.overlap(b["ov_write"], U[:, :2]) == pytest.approx(1.0)
    assert at.overlap(b["ov_read"], Vt[:2].T) == pytest.approx(1.0)
