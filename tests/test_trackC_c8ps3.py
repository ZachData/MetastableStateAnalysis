"""C8′ (s1′a), (s2″) (`design-C8ps3.md`): the MLP partition, SLQ's statistics, R_saddle's order."""
import numpy as np
import pytest

from trackC_writeup import c8ps3 as s3

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_spec_p_six_mlps():
    ks = [f"gpt_neox.layers.{b}.{x}" for b in range(6) for x in
          ("mlp.dense_h_to_4h.weight", "mlp.dense_4h_to_h.bias", "attention.dense.weight", "input_layernorm.weight")]
    ks += ["gpt_neox.embed_in.weight"]
    sp = s3.spec_p(ks)
    assert sorted(sp) == [f"M{b}" for b in range(6)]
    assert all(len(g) == 2 and all(".mlp." in k for k in g) for g in sp.values())


def test_slq_stats_on_a_known_tridiagonal():
    # a 2x2 T with eigenvalues 3 and -1, eigenvectors (1, 1)/√2 and (1, -1)/√2: weights 1/2 each
    st = s3.slq_stats([1.0, 1.0], [2.0])
    assert st["top"] == pytest.approx(3) and st["bottom"] == pytest.approx(-1)
    assert st["N_neg"] == pytest.approx(0.5) and st["N_pos"] == pytest.approx(0.5) and st["nu_neg"] == pytest.approx(0.5)
    flat = s3.slq_stats([10.0, 0.001, -0.05], [0.0, 0.0])   # diagonal: weight 1 on the first Ritz value
    assert flat["nu_neg"] == 0.0 and flat["N_pos"] == pytest.approx(1.0)


def test_r_saddle_order():
    T = {272: 0.1, 288: 0.2}
    assert s3.r_saddle(True, {272: 0.2, 288: 0.4}, T) == s3.MORE
    assert s3.r_saddle(True, {272: 0.05, 288: 0.1}, T) == s3.LESS
    assert s3.r_saddle(True, {272: 0.2, 288: 0.1}, T) == s3.COMPARABLE
    assert s3.r_saddle(False, {272: 0.2, 288: 0.4}, T) == s3.CHECK_FAILED
    assert s3.r_saddle(True, {272: float("nan"), 288: 0.4}, T) == s3.CHECK_FAILED
