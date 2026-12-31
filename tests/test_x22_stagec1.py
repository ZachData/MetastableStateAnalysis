"""trackC_writeup/x22_stagec1.py: the frozen verdict rule (no deps) and the sign-keeping edit (real torch)."""
import numpy as np
import pytest

from trackC_writeup import x22_stagec1 as s


def pair(T, D, confounded=False):
    return {"words": {"T": T, "D": D}, "confounded": confounded}


@pytest.mark.parametrize("a, b, want", [
    (pair("same", "less"), pair("same", "same"), "against H-T"),
    (pair("more", "more"), pair("more", "more"), "for H-T"),
    (pair("more", "more"), pair("same", "same"), "split"),
    (pair("same", "same"), pair("mixed", "same"), "split"),
    (pair("same", "same"), pair("same", "same", confounded=True), "confounded by the loss at step 0"),
])
def test_the_verdict_needs_both_pairs(a, b, want):
    assert s.verdict({"sym_vs_anti": a, "sym_vs_keep": b}) == want


@pytest.mark.smoke
def test_keep_adds_alpha_times_the_heads_own_map():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    plain, model = s.x19t.build(s.x19t.cfg("H8"), 1), s.x19t.build(s.x19t.cfg("H8"), 1)
    if not hasattr(model.config, "num_attention_heads"):
        pytest.skip("no head count on this transformers' config")
    s.edit(model, "keep", 1.0)
    for (_, h, q, o, dh, d), (_, _, q1, o1, _, _) in zip(s.c0.heads_of(plain), s.c0.heads_of(model)):
        _, _, V, O = s.c0.parts(q, o, h, dh, d)
        _, _, V1, O1 = s.c0.parts(q1, o1, h, dh, d)
        M0, M1 = (O @ V).numpy(), (O1 @ V1).numpy()
        assert np.allclose(M1 - M0, M0, atol=1e-5 * np.linalg.norm(M0))
